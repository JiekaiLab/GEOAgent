import warnings
import os
from pathlib import Path
from time import perf_counter
import hashlib
import json

# 1. Suppress Python-level warnings
warnings.filterwarnings("ignore", message="Accessing __path__ from .*")

# 2. Also suppress underlying C++ or environment variable triggered logs (optional)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import List, Dict, Any, Optional, Tuple

from config.config import Config


class BioReranker:
    def __init__(self, config: Config) -> None:
        self.cfg = config
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.device: Optional[str] = None
        self.last_run_events = []

    def _resolve_device(self) -> str:
        requested = getattr(self.cfg, 'RERANKER_DEVICE', 'auto').strip().lower()
        if requested == 'auto':
            requested = 'cuda' if torch.cuda.is_available() else 'cpu'
        try:
            device = torch.device(requested)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(
                'GEOAGENT_RERANKER_DEVICE must be cpu, auto, mps, cuda or cuda:N'
            ) from exc
        if device.type not in {'cpu', 'cuda', 'mps'}:
            raise ValueError('GEOAGENT_RERANKER_DEVICE must be cpu, auto, mps, cuda or cuda:N')
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested for the reranker but is not available')
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise ValueError(f'Reranker CUDA device index {device.index} is not available')
        if device.type == 'mps':
            mps = getattr(torch.backends, 'mps', None)
            if mps is None or not mps.is_available():
                raise RuntimeError('MPS was requested for the reranker but is not available')
        return str(device)

    def _init_model(self) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, str]:
        """Lazy model loading to save GPU memory"""
        if self.model is None:
            device = self._resolve_device()
            model_path = Path(self.cfg.RERANKER_MODEL_PATH).expanduser().resolve()
            if not model_path.is_dir():
                raise FileNotFoundError(
                    f'Reranker model directory does not exist: {model_path}. '
                    'Set GEOAGENT_RERANKER_MODEL_PATH to the local model directory.'
                )
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), local_files_only=True, trust_remote_code=False
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path),
                local_files_only=True,
                trust_remote_code=False,
                torch_dtype=torch.float16 if device.startswith('cuda') else torch.float32,
            ).to(device)
            model.eval()
            self.device, self.tokenizer, self.model = device, tokenizer, model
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
                s = str(val)[:1500] # Preserve the original per-field input budget.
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

        self.last_run_events = []
        started = perf_counter()

        model, tokenizer, device = self._init_model()

        # Prepare input pairs [Query, Document]
        texts = [self._format_record(rec) for rec in records]
        pairs = [[query, t] for t in texts]
        raw_lengths = [len(tokenizer(query, text, truncation=False)["input_ids"]) for text in texts]
        field_chars_removed = []
        for record in records:
            values = [str(record[field]) for field in self.cfg.GSE_IMPORTANT_FIELDS
                      if record.get(field) and str(record[field]).strip()]
            limit = 1500
            if not values:
                values, limit = [str(value) for value in record.values() if value], 500
            field_chars_removed.append(sum(max(0, len(value) - limit) for value in values))

        all_scores = []
        used_lengths = []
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
            used_lengths.extend(inputs["attention_mask"].sum(dim=1).cpu().tolist())

            with torch.no_grad():
                logits = model(**inputs).logits.squeeze(-1)
                # Use sigmoid to normalize scores to 0-1
                scores = torch.sigmoid(logits).cpu().tolist()

            if isinstance(scores, float):
                scores = [scores]
            all_scores.extend(scores)

        self.last_run_events = [{"stage": "reranker", "provider": "local_transformers",
            "requested_model": str(self.cfg.RERANKER_MODEL_PATH), "status": "ok",
            "seconds": perf_counter() - started, "device": device, "usage": None,
            "input_chars": sum(len(q) + len(t) for q, t in pairs),
            "prompt_sha256": hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest(),
            "max_length": self.cfg.RERANKER_MAX_LENGTH, "truncation_strategy": "longest_first",
            "field_char_limit": 1500, "fallback_field_char_limit": 500,
            "field_chars_removed": field_chars_removed,
            "batch_size": batch_size, "original_pair_tokens": raw_lengths,
            "used_pair_tokens": used_lengths,
            "truncated_records": sum(raw > used for raw, used in zip(raw_lengths, used_lengths))}]

        # Bind scores back to original data and sort
        for idx, score in enumerate(all_scores):
            records[idx]['rerank_score'] = score

        # Sort by rerank score from high to low
        records.sort(key=lambda x: x['rerank_score'], reverse=True)

        return records[:top_n]
