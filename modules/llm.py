import os
import json
import re
import openai
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union

# ===========================================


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
    client = openai.OpenAI(api_key=api_key, base_url=base_url)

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
        response = client.chat.completions.create(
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
        return []

    client = openai.OpenAI(api_key=api_key, base_url=base_url)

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
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={'type': 'json_object'}
        )

        raw_content = response.choices[0].message.content
        parsed = extract_json_from_llm(raw_content)
        
        valid_gse_set = set(parsed.get("valid_gse_ids", []))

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
    client = openai.OpenAI(api_key=api_key, base_url=base_url)

    # 1. Prepare metadata: to save tokens and improve accuracy, only select key description columns
    # Assume your df contains these columns, modify according to actual data if needed
    #cols_to_use = [c for c in ['GSM_ID', 'Title', 'Characteristics', 'Source name'] if c in samples_df.columns]
    #meta_subset = samples_df[cols_to_use].to_markdown()
    to_drop = ["relation", "gsm_link"]
    meta_subset = samples_df.drop(columns=to_drop, errors='ignore')
    meta_subset_str = meta_subset.to_string(
        max_rows=None,
        max_cols=None,
        line_width=1000,
        index=True
    )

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
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, # Low randomness for consistent naming logic
            response_format={'type': 'json_object'}
        )
        print(response)
        #return json.loads(response.choices[0].message.content)
        raw_content = response.choices[0].message.content
        parsed_data = extract_json_from_llm(raw_content)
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
    client = openai.OpenAI(api_key=api_key, base_url=base_url)

    # 1. Extract global context
    gse_context = f"""
    【Project Global Context】
    GSE ID: {gse_details.get('gse_id')}
    Title: {gse_details.get('title')}
    Summary:{gse_details.get('summary')}
    Overall Design: {gse_details.get('overall_design', 'N/A')}
    """

    # Extract sample metadata (if many samples, group them)
    cols_to_drop = ['relation', 'relation']
    tech_info = samples_df.drop(columns=cols_to_drop, errors='ignore').copy().to_markdown()

    prompt = f"""
    You are a senior bioinformatics expert. Please identify the specific omics technology and experimental platform for each GSM ID by integrating【Dataset Information】,【Sample Metadata】, and【Sample Processing Information】.

    ### Input Data Description
    - **Dataset Information:** Macroscopic description of the dataset.
    - **Sample Metadata:** Contains various metadata for each sample.
    - **Sample Processing Information:** Deduplicated sample information by experimental protocol, serving as key evidence for determining omics type. If multiple groups exist, the dataset may contain multiple omics technologies.

    #### 【Sample Processing Information】Parsing Rules:
    The JSON data below uses a "protocol clustering" format:
    - **`metadata`**: Contains the common extract_protocol and data_processing descriptions for this group of samples. This is the **only authoritative source for labeling**.
    - **`representative_gsm_ids`**: The specific sample list governed by this protocol. **Your task is to ensure every ID in the list is labeled based on this protocol.**
    - **`count`**: Total number of samples in this group.
    - **Your task:** Do not be distracted by complex information. Focus on technical descriptions in `metadata` (e.g., 10x, Single Cell, 10x Multiome, Cell Ranger ARC, ArchR, Cell Ranger, ATAC, HiChIP, etc.) to determine the omics technology for GSM IDs in representative_gsm_ids.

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
       - **Single-cell priority**: If Overall Design mentions single-cell technology, even if samples are labeled as RNA-SEQ, ATAC-SEQ, they must be identified as single-cell. Be aware of datasets containing both bulk and sc data.
       - **SHARE-seq/Multiome logic**: If a project measures two modalities of the same cell simultaneously, regardless of how sample titles are labeled, treat it as single-cell multiome.

    3. **Naming Convention (strict enforcement)**:
       - Format: "OmicsType(Specific Technology/Platform)".
       - For single-cell technologies, must include "sc" prefix.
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
       - If confirmed as single-cell but cannot identify specific non-10x technology, use "scRNA-seq(Other)".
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
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={'type': 'json_object'}
        )
        raw_content = response.choices[0].message.content
        # --- Use robust parsing logic ---
        parsed_data = extract_json_from_llm(raw_content)
        print(parsed_data['summary'])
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
    client = openai.OpenAI(api_key=api_key, base_url=base_url)

    # Prepare sample metadata
    to_drop = ["relation", "gsm_link"]
    samples_info = chip_df.drop(columns=to_drop, errors='ignore')
    #samples_info = chip_df[['gsm_id', 'title', 'source_name']].to_markdown()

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
        response = client.chat.completions.create(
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
        if isinstance(parsed_data, dict) and "design" in parsed_data:
            return parsed_data["design"]
        elif isinstance(parsed_data, list):
            return parsed_data

        return {"error": "AI response format mismatch", "raw": raw_content}
    except Exception as e:
        return {"error": str(e)}

