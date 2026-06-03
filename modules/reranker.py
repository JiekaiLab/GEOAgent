import warnings
import os

# 1. Suppress Python-level warnings
warnings.filterwarnings("ignore", message="Accessing __path__ from .*")

# 2. Also suppress underlying C++ or environment variable triggered logs (optional)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import List, Dict, Any, Tuple
import torch.nn as nn

from config.config import Config


class BioReranker:
    def __init__(self, config: Config) -> None:
        self.cfg = config
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.device: Optional[str] = None

    def _init_model(self) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, str]:
        """Lazy model loading to save GPU memory"""
        if self.model is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.RERANKER_MODEL_PATH)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.cfg.RERANKER_MODEL_PATH,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
            self.model.eval()
        assert self.model is not None and self.tokenizer is not None and self.device is not None
        return self.model, self.tokenizer, self.device

    def _format_record(self, record: Dict[str, Any], record_type: str = 'GSE') -> str:
        """Convert database records to reranker-understandable long text"""
        # Prefer using bioinformatics core fields defined in config
        fields = self.cfg.GSE_IMPORTANT_FIELDS if record_type == 'GSE' else self.cfg.GSM_IMPORTANT_FIELDS
        parts: List[str] = []

        for field in fields:
            val = record.get(field)
            if val and str(val).strip():
                s = str(val)[:1500] # Avoid single field being too long causing truncation of other fields
                parts.append(f"{field}: {s}")

        # If core fields are empty, fall back to iterating all fields
        if not parts:
            parts = [f"{k}: {str(v)[:500]}" for k, v in record.items() if v]

        return f"[{record_type}] " + " | ".join(parts)

    def rerank(self, query: str, records: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Fine ranking of search results
        records: List of dicts containing metadata
        """
        if not records:
            return []

        model, tokenizer, device = self._init_model()

        # Prepare input pairs [Query, Document]
        texts = [self._format_record(rec) for rec in records]
        pairs = [[query, t] for t in texts]

        all_scores = []
        batch_size = getattr(self.cfg, 'RERANKER_BATCH_SIZE', 4)

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.cfg.RERANKER_MAX_LENGTH,
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                logits = model(**inputs).logits.squeeze(-1)
                # Use sigmoid to normalize scores to 0-1
                scores = torch.sigmoid(logits).cpu().tolist()

            if isinstance(scores, float):
                scores = [scores]
            all_scores.extend(scores)

        # Bind scores back to original data and sort
        for idx, score in enumerate(all_scores):
            records[idx]['rerank_score'] = score

        # Sort by rerank score from high to low
        records.sort(key=lambda x: x['rerank_score'], reverse=True)

        return records[:top_n]