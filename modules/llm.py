import json
import re
import openai
import pandas as pd
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from urllib.parse import urlsplit
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Tuple, Union

# ===========================================

_MODEL_CALLS = ContextVar("geoagent_model_calls", default=None)


@contextmanager
def capture_model_calls(events):
    """Collect API telemetry in the current request without recording credentials."""
    token = _MODEL_CALLS.set(events)
    try:
        yield
    finally:
        _MODEL_CALLS.reset(token)


def _chat_completion(stage, api_key, base_url, **kwargs):
    payload = json.dumps(kwargs.get("messages", []), ensure_ascii=False, sort_keys=True)
    event = {"stage": stage, "provider": urlsplit(base_url or "https://api.openai.com").hostname,
             "started_at": datetime.now(timezone.utc).isoformat(),
             "requested_model": kwargs.get("model"), "temperature": kwargs.get("temperature"),
             "top_p": kwargs.get("top_p"), "seed": kwargs.get("seed"),
             "unspecified_parameters": [k for k in ("top_p", "seed") if k not in kwargs],
             "prompt_sha256": hashlib.sha256(payload.encode()).hexdigest(),
             "input_chars": len(payload), "local_truncation": False,
             "batching": "one request", "cache": False, "max_retries": None,
             "client_policy": "original SDK defaults", "retry_count": None,
             "usage": None, "status": "failed"}
    started = perf_counter()
    try:
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        retries = getattr(client, "max_retries", None)
        event["max_retries"] = retries if isinstance(retries, int) else None
        response = client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        event.update(status="ok", returned_model=getattr(response, "model", None),
                     response_id=getattr(response, "id", None),
                     system_fingerprint=getattr(response, "system_fingerprint", None),
                     usage=usage.model_dump() if hasattr(usage, "model_dump") else usage if isinstance(usage, dict) else None,
                     finish_reason=getattr(response.choices[0], "finish_reason", None))
        return response
    except Exception as exc:
        event["error_type"] = type(exc).__name__
        raise
    finally:
        event["seconds"] = perf_counter() - started
        sink = _MODEL_CALLS.get()
        if sink is not None:
            sink.append(event)


def _sample_frame(samples_df, drop_columns):
    """Validate original GSM IDs while retaining each task's original table format."""
    frame = samples_df.drop(columns=drop_columns, errors="ignore").copy()
    if "gsm_id" not in frame.columns and frame.index.name == "gsm_id":
        frame = frame.reset_index()
    if "gsm_id" not in frame.columns:
        raise ValueError("Sample input must contain original gsm_id values")
    ids = frame["gsm_id"].tolist()
    if len(set(ids)) != len(ids) or any(not isinstance(gid, str) or not re.fullmatch(r"GSM\d+", gid) for gid in ids):
        raise ValueError("Sample input has duplicate or invalid GSM IDs")
    return frame, set(ids)


def extract_json_from_llm(text: str) -> Optional[Dict[str, Any]]:
    """
    General LLM JSON parser:
    1. Automatically handle <think> tags and Markdown blocks
    2. Automatically fix search_string missing quotes
    3. Filter illegal control characters
    """
    if not text or not isinstance(text, str):
        return None

    # --- Stage 1: Unwrapping ---
    # Remove <think> tags and their content (adapt to DeepSeek and other models)
    content = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)

    # Extract Markdown JSON block content, keep full text if not found
    json_match = re.search(r'```json\s*(.*?)\s*```', content, flags=re.DOTALL)
    if json_match:
        content = json_match.group(1)
    else:
        # If no code block, try extracting content within outermost braces
        json_raw = re.search(r'(\{.*\})', content, flags=re.DOTALL)
        if json_raw:
            content = json_raw.group(1)

    # --- Stage 2: Cleaning ---
    content = content.strip()
    # Filter out invisible control characters 0-31, but keep newline (\n=10) and tab (\t=9)
    # Simply filter all < 32 that are not \n \t
    content = "".join(ch for ch in content if ord(ch) >= 32 or ch in "\n\t")

    # --- Stage 3: Try direct parsing ---
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # --- Stage 4: Targeted fix (Fixing) ---
    # Fix common error: "search_string": ( ... ) missing outer quotes
    # Logic: match where key is search_string, value starts with ( and ends with )
    content = re.sub(
        r'("search_string":\s*)\((.*?)\)(,\s*"|\s*\})',
        r'\1"(\2)"\3',
        content,
        flags=re.DOTALL
    )

    # Retry parsing
    try:
        return json.loads(content)
    except Exception as e:
        # Log error for debugging which case failed
        print(f"JSON parsing failed: {e}\nProcessed text snippet: {content[:100]}...")
        return None

def expand_search_intent(
    query_text: str,
    api_key: str,
    base_url: str,
    model_name: str
) -> Dict[str, Any]:
    if not api_key or not api_key.strip():
        return {"error": "LLM intent parsing is disabled: no API key configured."}

    prompt = f"""
    You are a senior bioinformatics expert. Please parse the user's GEO search query and generate SQLite FTS5 query statements.

    User search query: "{query_text}"

    Task requirements:
    1. Entity extraction: diseases, drugs, genes, cell types, GEO accession numbers.
    2. Synonym expansion: generate synonyms or scientific names for core entities.
    3. **Construct logical queries (strict constraints)**:
       - Connect same-dimension expanded terms with OR and enclose in parentheses, different dimensions with AND.
       - Append * wildcard to each keyword.
       - **Must ensure search_string value is a complete string with double quotes at both ends.**

    Please output strictly in the following JSON format:
    {{
      "entities": ["entity1", "entity2"],
      "omics_tags": ["technology1"],
      "search_string": "(\"A\"* OR \"B\"*) AND (\"C\"*)",
      "suggested_filters": {{"organism": "Homo sapiens/null", "gse_id": "GSE number/null"}}
    }}
    """

    try:
        response = _chat_completion("intent", api_key, base_url,
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a specialized assistant that strictly outputs JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,  # Maximum stability
            response_format={'type': 'json_object'}
        )

        raw_content = response.choices[0].message.content
        parsed_data = extract_json_from_llm(raw_content)
        if not isinstance(parsed_data, dict) or not isinstance(parsed_data.get("search_string"), str) or not parsed_data["search_string"].strip():
            return {"error": "LLM returned no valid search intent."}
        filters = parsed_data.get("suggested_filters")
        if not isinstance(filters, dict):
            filters = {}
        # Do not forward JSON null/string placeholders as an accession lookup.
        gse_id = filters.get("gse_id")
        filters["gse_id"] = gse_id.upper() if isinstance(gse_id, str) and re.fullmatch(r"GSE\d+", gse_id, re.IGNORECASE) else None
        parsed_data["suggested_filters"] = filters
        return parsed_data

    except Exception as e:
        return {
            "search_string": " OR ".join([f'"{t}"*' for t in query_text.split()]),
            "error": str(e)
        }

def filter_candidates_by_gse_id(
    search_term: str,
    candidates: List[Dict[str, Any]],
    api_key: str,
    base_url: str,
    model_name: str
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Use LLM to return selected GSE_ID list for robust filtering
    """
    if not candidates:
        return [], True
    if not api_key or not api_key.strip():
        return candidates, False

    # 1. Build concise context
    # Only pass GSE_ID and core metadata
    review_list = []
    for cand in candidates:
        title = cand.get('title', 'N/A')
        summary = cand.get('summary', 'N/A')
        design = cand.get('overall_design', 'N/A')

        #context_text = (
        #    f"Title: {title} | "
        #    f"Summary: {summary[:300]}... | "
        #    f"Design: {design[:300]}..."
        #).replace('\n', ' ')

        context_text = (
            f"Title: {title} | "
            f"Summary: {summary}... | "
            f"Design: {design}..."
        ).replace('\n', ' ')

        review_list.append({
            "gse_id": cand.get('gse_id'),
            "text": context_text
        })

    prompt = f"""
    ### Task
    You are a bioinformatics expert. Please analyze the user's search intent and select datasets from the candidate GSE list that【fully meet】the requirements.

    ### User Intent
    "{search_term}"

    ### Candidate Datasets (JSON)
    {json.dumps(review_list, ensure_ascii=False)}

    ### Exclusion Logic
    - Technology mismatch: e.g., requesting scRNA-seq but actual is Bulk RNA-seq.
    - Status mismatch: e.g., requesting native cells but actual is induced (iPSC) or organoid.
    - Treatment mismatch: e.g., requesting Sorafenib treatment but not involved in the dataset.

    ### Output
    Return only JSON format with key "valid_gse_ids".
    Example: {{"valid_gse_ids": ["GSE123", "GSE456"]}}
    """

    try:
        response = _chat_completion("verification", api_key, base_url,
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={'type': 'json_object'}
        )

        raw_content = response.choices[0].message.content
        parsed = extract_json_from_llm(raw_content)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("valid_gse_ids"), list):
            return candidates, False
        if any(not isinstance(gid, str) for gid in parsed["valid_gse_ids"]):
            return candidates, False
        valid_gse_set = {gid.upper() for gid in parsed["valid_gse_ids"]}
        if not valid_gse_set <= {c["gse_id"] for c in candidates}:
            return candidates, False

        # 2. Extract subset using list comprehension for efficient filtering
        filtered_candidates = [
            c for c in candidates
            if c.get('gse_id') in valid_gse_set
        ]

        return filtered_candidates, True

    except Exception as e:
        print(f"LLM filtering error: {e}")
        return candidates, False

def generate_sample_names(
    samples_df: pd.DataFrame,
    api_key: str,
    base_url: str,
    model_name: str
) -> Dict[str, Any]:
    """
    Analyze sample metadata and generate concise, unique biological naming.
    Return format: { "gsm_map": { "GSMxxx": "Heart_Day1_Rep1", ... }, "naming_logic": "..." }
    """
    if not api_key or not api_key.strip():
        return {"error": "An API key is required for sample naming."}

    meta_subset, input_ids = _sample_frame(samples_df, ["relation", "gsm_link"])
    meta_subset_str = meta_subset.to_string(max_rows=None, max_cols=None, max_colwidth=None,
                                          line_width=1000, index=True)

    prompt = f"""
    You are a senior computational biology expert. Please analyze the sample metadata below and create concise, professional, and readable names for【each】GSM ID.

    Naming conventions:
    1. Format: [Tissue/Cell Type]_[Treatment/Stage]_[Replicate (if applicable)].
    2. Use underscore separators, avoid spaces or special characters.
    3. Keep names concise (e.g., Control -> Ctrl, Replicate -> Rep).
    4. Distinguish biological replicates as Rep1, Rep2 when they have the same biological meaning in the same batch.
    5. Prioritize extracting "difference points" between samples as names; focus on identifying true "independent variables" (e.g., different drug concentrations, developmental stages) as distinguishing factors.
    6. Preserve information from the title column as much as possible.
    7. If there are no replicates, Rep suffix is not necessary.
    8. For scMultiome samples, you must identify paired samples and assign them identical names!

    Multiome sample pairing logic:
    1. **Multiome physical pairing identification (critical)**:
       - In technologies like scMultiome, SHARE-seq, SNARE-seq, the same biological sample produces multiple omics data (e.g., RNA and ATAC) simultaneously.
       - **Identification criteria**: If multiple GSM IDs show they are from the【same cell capture batch】or【same library ID (Library ID/Pool ID)】, and their biological attributes (tissue, time point, genotype) are identical, they must be assigned【identical names】.
       - **Distinguish technical details**: Terms like _RNA, _chromatin, _Expression in titles only represent sequencing modalities, not differences between samples. These technical suffixes should be ignored when naming.
       - **Example**: 'E14_rep_1_scMultiome_RNA' and 'E14_rep_1_scMultiome_chromatin' belong to the same cell batch with two modalities, both should be named 'E14_rep1'.

    Sample metadata to process:
    {meta_subset_str}

    Output strictly in JSON format:
    1. "gsm_map": keys are GSM IDs, values are your generated New_Name.
    2. "naming_logic": briefly describe your main naming basis (e.g., based on treatment concentration, time point, etc.).
    """

    try:
        response = _chat_completion("sample_naming", api_key, base_url,
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, # Low randomness for consistent naming logic
            response_format={'type': 'json_object'}
        )
        #return json.loads(response.choices[0].message.content)
        raw_content = response.choices[0].message.content
        parsed_data = extract_json_from_llm(raw_content)
        if not isinstance(parsed_data, dict) or not isinstance(parsed_data.get("gsm_map"), dict):
            return {"error": "LLM returned no valid sample-name mapping."}
        if set(parsed_data["gsm_map"]) != input_ids:
            return {"error": "LLM mapping does not match the original GSM IDs."}
        return parsed_data

    except Exception as e:
        return {"error": str(e)}

def identify_gsm_omics(
    samples_df: pd.DataFrame,
    gse_details: Dict[str, Any],
    gsm_protocol: str,
    api_key: str,
    base_url: str,
    model_name: str
) -> Dict[str, Any]:
    """
    Analyze sample metadata and identify the specific omics technology for each GSM.
    Return format: { "GSMxxx": "ATAC-Seq", "GSMyyy": "ChIP-Seq", ... }
    """
    if not api_key or not api_key.strip():
        return {"error": "An API key is required for omics identification."}

    # 1. Extract global context
    gse_context = f"""
    【Project Global Context】
    GSE ID: {gse_details.get('gse_id')}
    Title: {gse_details.get('title')}
    Summary:{gse_details.get('summary')}
    Overall Design: {gse_details.get('overall_design', 'N/A')}
    """

    # Extract sample metadata (if many samples, group them)
    tech_frame, input_ids = _sample_frame(samples_df, ["relation"])
    tech_info = tech_frame.to_markdown()

    prompt = f"""
    You are a senior bioinformatics expert. Please identify the specific omics technology and experimental platform for each GSM ID by integrating【Dataset Information】,【Sample Metadata】, and【Sample Processing Information】.

    ### Input Data Description
    - **Dataset Information:** Macroscopic description of the dataset.
    - **Sample Metadata:** Contains various metadata for each sample.
    - **Sample Processing Information:** Deduplicated sample information by experimental protocol, serving as key evidence for determining omics type. If multiple groups exist, the dataset may contain multiple omics technologies.

    #### 【Sample Processing Information】Parsing Rules:
    The JSON data below uses a "protocol clustering" format:
    - **`metadata`**: Shared extract_protocol and data_processing text. Submitters may describe several libraries in one protocol.
    - **`representative_gsm_ids`**: All samples sharing this text. Classify each GSM by its own library, even when its protocol or platform is shared.
    - **`count`**: Total number of samples in this group.
    - Match the GSM title, library type, strategy and sample attributes to the relevant part of the protocol. Use the study design to resolve missing details.

    ### Data to Analyze
    Dataset Information:
    {gse_context}
    Sample Metadata:
    {tech_info}
    Sample Processing Information:
    {gsm_protocol}

    ### Task Requirements:
    1. **Precise technology and platform identification**:
       - Identify basic omics types: RNA-seq, ATAC-seq, Multiome (simultaneous RNA+ATAC), ChIP-seq, etc.
       - Identify sequencing platform/throughput: Bulk (conventional), 10x (Chromium), Smart-seq2, SHARE-seq, Drop-seq, Microwell-seq, sci-RNA-seq, Seq-well, etc.

    2. **Decision Logic**:
       - Identify what each library measures before assigning its platform. Distinguish gene expression (GEX) from receptor profiling (e.g., TCR or BCR), and genomic methylation assays (e.g., RRBS) from RNA expression. Use the most specific assay supported by that GSM.
       - Distinguish whole cells, isolated nuclei and bulk samples using evidence applicable to that GSM. Assign a multiome branch only when the library belongs to a joint assay; use the corresponding RNA or ATAC branch label.

    3. **Naming Convention (strict enforcement)**:
       - Format: "OmicsType(Specific Technology/Platform)".
       - For standalone 10x gene expression, use "scRNA-seq(10x)" for whole cells and "snRNA-seq(10x)" for isolated nuclei. For a confirmed 10x RNA+ATAC multiome, retain the exact scMultiome branch labels below, including for nuclei.
       - Preserve the exact spelling of the supported examples when applicable. For another defined assay use its standard name (e.g., RRBS, scTCR-seq). Append a single-cell library technology when known, never the sequencing instrument or antibody target.
       - Examples:
         - "scRNA-seq(10x)"
         - "scATAC-seq(10x)"
         - "scRNA-seq(10x scMultiome)"
         - "scATAC-seq(10x scMultiome)"
         - "RNA-seq"  # bulk RNA sequencing
         - "ATAC-seq" # bulk ATAC sequencing
         - "ChIP-seq"
         - "Hi-C"
         - "Other"
         - "scRNA-seq(Smart-seq2)"
         - "scATAC-seq(SHARE-seq)"
         - "scRNA-seq(SHARE-seq)"

    4. **Single-cell data label generation rules**:
       - For single-cell data, focus on determining if it's 10x.
       - Prioritize extracting specific technology names from context (e.g., SHARE-seq, Smart-seq2, Drop-seq, etc.).
       - If the platform is unknown, keep the identified assay; use "(Other)" for an unknown single-cell platform.
       - Pay attention to whether it's multiome data. For 10x multiome, write "(10x scMultiome)", other platforms as well.
       - Do not infer without clear evidence. If no clear evidence for sc platform, can write "(Other)".

    5. **Technology Identification Dictionary (Reference Standard)**
    - **scRNA-seq (single-cell transcriptomics)**: 10x Genomics, Chromium, Smart-seq2/3, Drop-seq, Seq-Well, sci-RNA-seq, Microwell-seq.
    - **scATAC-seq (single-cell chromatin accessibility)**: 10x ATAC, sci-ATAC-seq, snATAC-seq.
    - **scMultiome (single-cell multiome - simultaneous measurement)**:
        * SHARE-seq (RNA + ATAC)
        * 10x Multiome (RNA + ATAC)
        * SNARE-seq (RNA + ATAC)
        * Paired-seq (RNA + ATAC)
        * sci-CAR (RNA + ATAC)
        * CITE-seq (RNA + protein/ADT)
        * REAP-seq (RNA + protein/ADT)
    - **Bulk (conventional/population sequencing)**: Traditional RNA-seq, ATAC-seq, ChIP-seq (non-single-cell level).

    ### Strictly output in JSON format:
    {{
      "gsm_map": {{ "GSMxxx": "label", "GSMyyy": "label" }},
      "summary": "Overall evaluation of the project's experimental technology (e.g., although labeled as RNA-SEQ, Design explicitly mentions 10x Chromium platform, therefore identified as scRNA-seq(10x))"
    }}
    """

    try:
        response = _chat_completion("omics", api_key, base_url,
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={'type': 'json_object'}
        )
        raw_content = response.choices[0].message.content
        # --- Use robust parsing logic ---
        parsed_data = extract_json_from_llm(raw_content)
        if not isinstance(parsed_data, dict) or not isinstance(parsed_data.get("gsm_map"), dict):
            return {"error": "LLM returned no valid omics mapping."}
        if set(parsed_data["gsm_map"]) != input_ids:
            return {"error": "LLM mapping does not match the original GSM IDs."}
        return parsed_data
    except Exception as e:
        return {"error": str(e)}

def analyze_chipseq_design(
    chip_df: pd.DataFrame,
    api_key: str,
    base_url: str,
    model_name: str
) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Specially designed for ChIP-Seq samples: antibody identification and control sample pairing
    """
    if not api_key or not api_key.strip():
        return {"error": "An API key is required for ChIP-seq pairing."}

    samples_frame, input_ids = _sample_frame(chip_df, ["relation", "gsm_link"])
    samples_info = samples_frame.to_string(max_rows=None, max_cols=None, max_colwidth=None,
                                          index=True)

    prompt = f"""
    You are a ChIP-Seq experimental expert. Please analyze the sample metadata below to complete antibody identification and control sample pairing.

    Tasks:
    1. Identify the "Antibody" for each sample (e.g., H3K4me3, Input/IgG, etc.).
    2. Find the most suitable "Control_ID" for each experimental sample.

    Sample data:
    {samples_info}

    Strictly output in JSON format, must contain only one key named "design" with a list value.
    Output example:
    {{
        "design": [
            {{"gsm_id": "GSM5070825", "antibody": "MBD2", "control_id": "GSM5070831"}},
            {{"gsm_id": "GSM5070831", "antibody": "Input", "control_id": null}}
        ]
    }}
    """

    try:
        response = _chat_completion("chip_pairing", api_key, base_url,
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={'type': 'json_object'}
        )
        #return json.loads(response.choices[0].message.content)
        raw_content = response.choices[0].message.content
        # --- Use robust parsing logic ---
        parsed_data = extract_json_from_llm(raw_content)
        #return parsed_data
                # 2. Key point: ensure we return a list, not an AI-mangled dictionary
        design = parsed_data.get("design") if isinstance(parsed_data, dict) else parsed_data
        if isinstance(design, list) and all(isinstance(item, dict) and isinstance(item.get("gsm_id"), str) for item in design):
            returned_ids = [item["gsm_id"] for item in design]
            if set(returned_ids) != input_ids or len(returned_ids) != len(input_ids):
                return {"error": "ChIP output does not cover the original GSM IDs exactly once."}
            if any(item.get("control_id") is not None and
                   (item["control_id"] not in input_ids or item["control_id"] == item["gsm_id"]) for item in design):
                return {"error": "ChIP output contains unknown or self-referencing control IDs."}
            return design

        return {"error": "AI response format mismatch", "raw": raw_content}
    except Exception as e:
        return {"error": str(e)}

