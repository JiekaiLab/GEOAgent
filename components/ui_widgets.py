import streamlit as st
import pandas as pd
from modules.database import GseSqliteManager, GseVectorManager
from modules.reranker import BioReranker
from modules.llm import expand_search_intent, filter_candidates_by_gse_id, identify_gsm_omics, generate_sample_names, analyze_chipseq_design
from config.config import Config as cfg
import re
import io
import time
import json
import threading
from typing import Dict, List, Any, Optional

# ==========================================================
# 1. Dataset retrieval for user requirements
# ==========================================================
@st.cache_resource(show_spinner=False)
def _get_vector_manager(config_key: tuple):
    """Share the local vector client across Streamlit reruns and sessions."""
    return GseVectorManager(cfg)


@st.cache_resource(show_spinner=False)
def _get_reranker(config_key: tuple):
    """Reuse the model; serialize lazy initialization and inference."""
    return BioReranker(cfg), threading.Lock()


def search(
    search_term: str,
    limit: int,
    api_key: str,
    base_url: str,
    model_name: str
) -> List[Dict[str, Any]]:
    """UI adapter for the same auditable core used by headless evaluations."""
    from modules.retrieval import RetrievalOptions, search_datasets
    use_llm = bool(api_key and api_key.strip())
    vector_key = (str(cfg.CHROMA_PERSIST_DIR), cfg.COLLECTION_NAME, cfg.EMBED_MODEL,
                  cfg.OLLAMA_BASE_URL, getattr(cfg, "EMBED_QUERY_PREFIX", ""))
    reranker_key = (str(cfg.RERANKER_MODEL_PATH), cfg.RERANKER_BATCH_SIZE,
                    cfg.RERANKER_MAX_LENGTH, getattr(cfg, "RERANKER_DEVICE", "auto"),
                    tuple(cfg.GSE_IMPORTANT_FIELDS), tuple(cfg.GSM_IMPORTANT_FIELDS))

    class LockedReranker:
        def rerank(self, *args, **kwargs):
            model, lock = _get_reranker(reranker_key)
            with lock:
                result = model.rerank(*args, **kwargs)
                self.last_run_events = getattr(model, "last_run_events", [])
                return result

    status = st.empty()
    def progress(event):
        if event["status"] == "running":
            status.caption(f"Running {event['stage']}…")

    output = search_datasets(
        search_term, RetrievalOptions(final_top_k=limit, use_intent=use_llm,
                                      use_verification=use_llm), config=cfg,
        api_key=api_key, base_url=base_url, model_name=model_name,
        services={"sql": lambda: GseSqliteManager(cfg.DB_PATH),
                  "vector": lambda: _get_vector_manager(vector_key),
                  "reranker": LockedReranker(), "intent": expand_search_intent,
                  "verifier": filter_candidates_by_gse_id}, progress=progress)
    status.empty()
    st.session_state.search_trace = output
    if not use_llm:
        st.info("Local search mode: No LLM intent parsing or logical verification is performed.")
    for error in output["errors"]:
        st.warning(f"{error['stage']} unavailable ({error['type']}); inspect the search trace for details.")
    if output["status"] == "error":
        st.warning("Search could not complete successfully; this is not a confirmed empty result.")
    return output["results"]


def render_search_section(top_k: int) -> None:
    """1. Search area logic - Added direct GSE ID search support"""
    with st.container(border=True):
        st.write("**Enter keywords or GSE_ID to search datasets:**")
        col_s1, col_s2 = st.columns([4, 1])

        search_query = col_s1.text_input(
            "Enter keywords or GSE ID",
            value="liver cancer sequencing",
            key="user_search_input",
            label_visibility="collapsed"
        )

        if col_s2.button("🔎 Search", width='stretch'):
            search_term = search_query.strip()

            if not search_term:
                st.warning("Enter a keyword query or a GSE accession.")
            else:
                api_key = st.session_state.get("api_key")
                base_url = st.session_state.base_url
                model_name = st.session_state.model_name
                with st.status(f"Searching for datasets related to '{search_term}'...", expanded=True) as status:
                    try:
                        results = search(search_term, top_k, api_key, base_url, model_name)
                        trace_status = st.session_state.search_trace["status"]
                        if trace_status == "error":
                            st.session_state.search_results = None
                            status.update(label="Search failed; no confirmed empty result", state="error", expanded=True)
                        else:
                            label = "Search completed with unavailable stages" if trace_status == "degraded" else f"Search for '{search_term}' completed"
                            status.update(label=label, state="complete", expanded=trace_status == "degraded")
                            st.session_state.search_results = results
                    except Exception as exc:
                        st.session_state.search_results = None
                        st.error(f"Search could not complete. Check the local database configuration. {exc}")
                        status.update(label="Search failed", state="error", expanded=True)

    # Check if search_results is None (not searched) or empty list (searched but no results)
    if st.session_state.search_results is not None:
        if len(st.session_state.search_results) > 0:
            st.divider()
            st.subheader(f"🎯 Found {len(st.session_state.search_results)} most relevant results:")
            for res in st.session_state.search_results:
                gid = res['gse_id']
                #with st.expander(f"**{gid}**: {res['title'][:80]}...(Rank: {res['score']:.2f})"):
                #with st.expander(f"**{gid}**: {res['matched_gsms'][:80]}"):
                score = res.get('rerank_score')
                score_label = f"Score {score:.2f}" if score is not None else "Not reranked"
                with st.expander(f"**{gid}**: {res.get('title') or 'Untitled dataset'} ({score_label})"):
                    clean_summary = (res.get('summary') or '').replace('Â', ' ').strip()
                    st.write(clean_summary)
                    if st.button(f"🎯 Select {gid}", key=f"sel_{gid}"):
                        st.session_state.selected_gse = gid
                        st.session_state.ai_result_identify_gsm_omics = None
                        st.session_state.ai_result = None
                        st.session_state.final_df = None
                        st.session_state.show_biostream_area = False
                        st.rerun()
        else:
            # --- Core improvement: Handle empty search results ---
            st.divider()
            with st.container(border=True):
                st.warning(f"🔦 No GSE records found related to **'{search_query}'**")
                st.markdown("""
                **Suggestions:**
                * Check if GSE ID format is correct (e.g., GSE156337)
                * Use more general keywords (e.g., use 'liver' instead of specific disease names)
                * Try English keywords (GEO database is primarily in English)
                """)
                if st.button("Clear Search State"):
                    st.session_state.search_results = None
                    st.rerun()

# ==========================================================
# 2. Details retrieval function (when user selects a GSE_ID to view)
# ==========================================================
@st.cache_data(show_spinner=False)  # Key modification: disable default loading hint
def get_full_samples_data(gse_id: str) -> Dict[str, Any]:
    """
    Cached function: Fetch GSE details and all GSM batch metadata in one call.
    Only re-runs database query when gse_id changes.
    """
    mgr = GseSqliteManager(cfg.DB_PATH)
    try:
        details = mgr.get_gse_details(gse_id, include_sample_description=True)
        if "error" in details:
            return details
        samples = details.get('samples') or []
        sample_descriptions = {row['gsm_id']: row.pop('description') for row in samples if 'description' in row}
        samples_df = pd.DataFrame(samples)
        if samples_df.empty:
            samples_df = pd.DataFrame(columns=['gsm_id', 'title', 'source_name', 'library_strategy', 'organism'])
        gsm_ids = samples_df['gsm_id'].tolist()
        batch_attrs = mgr.get_batch_gsm_details(gsm_ids)
        gsm_protocol = mgr.get_representative_gsm_metadata(gsm_ids, fields=["extract_protocol", "data_processing"])
        gsm_protocol = json.dumps(gsm_protocol, indent=2, ensure_ascii=False)
    finally:
        mgr.close()

    # 3. Merge data and process links
    attr_df = pd.DataFrame.from_dict(batch_attrs, orient='index')
    full_df = samples_df.merge(attr_df, left_on='gsm_id', right_index=True, how='left')
    #full_df['gsm_id2'] = full_df['gsm_id'].apply(
    full_df['gsm_link'] = full_df['gsm_id'].apply(
        lambda x: f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={x}"
    )

    # Store details in DataFrame metadata or return separately
    return {"details": details, "full_df": full_df, "gsm_protocol": gsm_protocol,
            "sample_descriptions": sample_descriptions}

def render_gse_details(
    details: Dict[str, Any],
    full_df: pd.DataFrame
) -> None:
    """2. Dataset basic details display"""
    st.markdown(f"### 🧐 Dataset Details: [{st.session_state.selected_gse}](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={st.session_state.selected_gse})")
    m1, m2 = st.columns(2)
    m1.metric("Samples", details.get('sample_count', 0))
    m2.metric("Release Date", details.get('release_date', 'N/A'))

    st.markdown(f"##### **Title**:  {details.get('title', 'N/A')}")

    with st.expander("View Summary & Design"):
        st.write(f"**Summary**: {details.get('summary')}")
        st.write(f"**Design**: {details.get('overall_design')}")


    # Citation & Platform links rendering...
    pmid_raw = details.get('pubmed_id', '')
    publications = details.get('publications') or {}

    if pmid_raw and str(pmid_raw).lower() != 'nan':
        # 1. Normalize to list
        pmid_list = [p.strip() for p in str(pmid_raw).split(';') if p.strip()]
        num_cites = len(pmid_list)

        for i, pmid in enumerate(pmid_list, 1):
            pub_info = publications.get(pmid)

            title = pub_info['title'] if pub_info and pub_info.get('title') else f"PubMed ID: {pmid}"
            prefix = "Citation" if num_cites == 1 else f"Citation {i}"
            st.markdown(f"###### **{prefix}**:  [{title}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)")

            with st.expander("View Abstract"):
                abstract = (pub_info or {}).get('abstract') or ""
                match = re.search(r'\bCopyright\b', abstract, re.IGNORECASE)
                if match:
                    abstract = abstract[:match.start()].strip()
                st.write(f"{abstract}")

    cols_to_drop = ['gsm_id', 'relation']
    full_df2 = full_df.drop(columns=cols_to_drop, errors='ignore').copy()
    head_cols = ['gsm_link']
    remaining_cols = [col for col in full_df2.columns if col not in head_cols]
    full_df2 = full_df2[head_cols + remaining_cols]
    st.dataframe(
        full_df2,
        column_config={"gsm_link": st.column_config.LinkColumn("GSM ID", display_text=r"acc=(GSM\d+)")},
        width='stretch', hide_index=True
    )

# ==========================================================
# 3. Get download links and metadata for user-required samples
# ==========================================================
def show_no_data_report(selected_omics: List[str]) -> None:
    """4. Text report function"""
    with st.container(border=True):
        st.error(f"⚠️ No raw sequencing links found in {selected_omics}")
        st.markdown("""
        **Common reasons:**
        - This sample only uploaded Processed Data (e.g., .bw)
        - SRA database indexing delay
        - Non-sequencing platform (e.g., Microarray)
        """)

def sample_naming_frame(frame: pd.DataFrame, sample_descriptions: Optional[Dict[str, Optional[str]]]) -> pd.DataFrame:
    """Add the selected GSMs' raw descriptions only to the naming input."""
    if not sample_descriptions:
        return frame
    descriptions = frame['gsm_id'].map(sample_descriptions).fillna('')
    if not descriptions.ne('').any():
        return frame
    column = 'description'
    while column in frame.columns:  # Preserve any submitter attribute with the same name.
        column = 'gsm_metadata.' + column
    return frame.assign(**{column: descriptions})

def run_download_logic(
    full_df: pd.DataFrame,
    selected_omics: List[str],
    target_gsms: List[str],
    api_key: str,
    base_url: str,
    model_name: str,
    *, sample_descriptions: Optional[Dict[str, Optional[str]]] = None
) -> Optional[pd.DataFrame]:
    """3. Core download link extraction logic (including ChIP-Seq pairing)"""
    if not api_key or not api_key.strip():
        st.warning("An API key is required for sample naming and relationship pairing.")
        return None
    target_gsms_df = full_df[full_df['gsm_id'].isin(target_gsms)].copy()
    full_df = full_df[full_df['gsm_id'].isin(target_gsms)].copy()

    if not target_gsms:
        st.warning("Please select at least one sample.")
        return
    # Define sample names:
    with st.spinner(f"🧠 {model_name} Naming samples..."):
        naming_df = sample_naming_frame(full_df, sample_descriptions)
        result = generate_sample_names(naming_df, api_key, base_url, model_name)
        if not isinstance(result, dict) or "error" in result or not isinstance(result.get('gsm_map'), dict):
            st.error(result.get('error', 'Sample naming did not return a valid mapping.') if isinstance(result, dict) else 'Sample naming did not return a valid mapping.')
            return None
        full_df['Sample'] = full_df['gsm_id'].map(result['gsm_map'])

    # A. ChIP-Seq deep analysis
    chip_design_map = {}
    if any("ChIP-seq" in s for s in selected_omics):
        with st.spinner(f"🧬 {model_name} Analyzing ChIP-Seq Antibody/Control pairing..."):
            chip_samples = target_gsms_df[target_gsms_df['AI_Omics'].str.contains("ChIP-seq", na=False)]
            chip_res = analyze_chipseq_design(chip_samples, api_key, base_url, model_name)
            if not isinstance(chip_res, list):
                st.error(chip_res.get('error', 'ChIP-seq pairing did not return a valid design.') if isinstance(chip_res, dict) else 'ChIP-seq pairing did not return a valid design.')
                return None
            chip_design_map = {item['gsm_id']: item for item in chip_res}

    # B. SRA penetration fetch
    df_dict = {}
    progress_bar = st.progress(0)
    status_text = st.empty()
    from modules.fetch_gsm_info import get_gsm_info

    try:
        full_df_lookup = full_df.set_index('gsm_id')
        for i, gsm_id in enumerate(target_gsms):
            status_text.text(f"Fetching SRA data for {gsm_id}... ({i+1}/{len(target_gsms)})")
            #gsm_data_df = get_gsm_info(full_df_lookup, gsm_id)
            gsm_data_df = get_gsm_info(gsm_id)

            if not gsm_data_df.empty:
                # Inject chip design info
                if gsm_id in chip_design_map:
                    gsm_data_df['Antibody'] = chip_design_map[gsm_id].get('antibody')
                    gsm_data_df['Control_ID'] = chip_design_map[gsm_id].get('control_id')
                df_dict[gsm_id] = gsm_data_df
            progress_bar.progress((i + 1) / len(target_gsms))

        # C. Display results
        if df_dict:
            merged_df = pd.concat(df_dict.values(), ignore_index=True)
            st.success("✅ Download list ready")
            final_df = pd.merge(
                merged_df,
                full_df,
                left_on='GSM_ID',
                right_on='gsm_id',
                how='left'
                )

            # 1. Define columns to drop (after deduplication)
            to_drop = ["gsm_id", "relation", "gsm_link", "semantic_name", "filename", "SRX_ID", "size", "raw_size", "date", "supertype", "location"]
            df_clean = final_df.drop(columns=to_drop, errors='ignore')

            # 2. Rename
            rename_dict = {
                'SRR_ID': 'SRR',
                'url': 'SRR_AWS_URL',
                'md5': 'SRR_AWS_MD5',
                'title': 'Title'
            }
            df_clean = df_clean.rename(columns=rename_dict)
            print(type(st.session_state.selected_gse))
            df_clean['GSE_ID'] = st.session_state.selected_gse
            omics_map = {
                "RNA-seq": "RNA",
                "scRNA-seq(10x)": "scRNA",
                "snRNA-seq(10x)": "scRNA",
                "ATAC-seq": "ATAC",
                "scATAC-seq(10x)": "scATAC",
                "ChIP-seq": "ChIP",
                "scRNA-seq(10x scMultiome)": "scMultiome",
                "scATAC-seq(10x scMultiome)": "scMultiome"
            }

            library_type_map = {
                "RNA-seq": "RNA",
                "scRNA-seq(10x)": "RNA",
                "snRNA-seq(10x)": "RNA",
                "ATAC-seq": "ATAC",
                "scATAC-seq(10x)": "ATAC",
                "ChIP-seq": "ChIP",
                "scRNA-seq(10x scMultiome)": "RNA",
                "scATAC-seq(10x scMultiome)": "ATAC"
            }

            # Option A: Use map (if AI_Omics only has these values and no null values)
            df_clean['Type'] = df_clean['AI_Omics'].map(omics_map)
            df_clean['Library_type'] = df_clean['AI_Omics'].map(library_type_map)
            df_clean = df_clean.drop(columns=['AI_Omics'])
            # 3. Reorder columns
            # First extract specified column names
            base_cols = ["Sample", "GSE_ID", "GSM_ID", "Title", "Type", "Library_type"]
            suffix_cols = ["SRR", "SRR_AWS_URL", "SRR_AWS_MD5"]
            # Key columns: check if this specific set of ChIP-seq related columns exists
            chip_specific = ["Antibody", "Control_ID"]

            # 2. Dynamically determine final cols_ordered
            # Check if df_clean simultaneously contains these columns
            if all(col in df_clean.columns for col in chip_specific):
                cols_ordered = base_cols + chip_specific + suffix_cols
            else:
                cols_ordered = base_cols + suffix_cols
            # Find remaining columns
            remaining_cols = [c for c in df_clean.columns if c not in cols_ordered]
            # Reassemble
            df_clean = df_clean[cols_ordered + remaining_cols]

            return(df_clean)
        else:
            show_no_data_report(selected_omics) # Call text report function
    except Exception as e:
        st.error(f"Failed to extract links: {e}")

# ==========================================================
# 4. Upstream pipeline execution code
# ==========================================================
def show_pipeline_command_area(
    full_df: pd.DataFrame,
    selected_omics: List[str]
) -> None:
    # --- 1. Configuration standards definition ---
    #SUPPORTED_OMICS = ["RNA-seq", "scRNA-seq(10x)", "ATAC-seq", "scATAC-seq(10x)", "ChIP-seq", "scRNA-seq(10x scMultiome)","scATAC-seq(10x scMultiome)"]
    SUPPORTED_OMICS = ["RNA", "scRNA", "ATAC", "scATAC", "ChIP", "scMultiome"]
    SUPPORTED_SPECIES = ["Homo sapiens", "Mus musculus"]
    SPECIES_TO_REF = {"Homo sapiens": "GRCh38", "Mus musculus": "mm10"}

    OMIC_TO_WF = {
                "RNA-seq": "RNA",
                "scRNA-seq(10x)": "scRNA",
                "ATAC-seq": "ATAC",
                "scATAC-seq(10x)": "scATAC",
                "ChIP-seq": "ChIP",
                "10x scMultiome": "scMultiome"
                #"scRNA-seq(10x scMultiome)": "scMultiome",
                #"scATAC-seq(10x scMultiome)": "scMultiome"
    }

    st.info("💡 Based on metadata identification results, the following execution plan has been generated for you. If running on a local cluster (e.g., Slurm), remember to add `-profile slurm,docker` to the command.")
    # --- 2. Core filtering and unsupported prompts ---
    # A. Filter omics selected by user and supported by system
    valid_omics = [o for o in full_df['Type'].unique() if o in SUPPORTED_OMICS]
    print(valid_omics)

    # 2. Cross-group by omics and species
    for workflow_name in valid_omics:
        print(workflow_name)
        omic_label = [k for k, v in OMIC_TO_WF.items() if v == workflow_name][0]
        # Filter data for this omics (note: matching logic should be consistent with identify_gsm_omics labels)
        omic_df = full_df[full_df['Type'] == workflow_name]
        #print(omic_df)
        if omic_df.empty:
            continue

        for species_name in omic_df['organism'].unique():
            sub_df = omic_df[omic_df['organism'] == species_name]

            # Species support check
            is_supported = species_name in SUPPORTED_SPECIES
            ref_version = SPECIES_TO_REF.get(species_name, "YOUR_CUSTOM_REF")

            with st.expander(f"📦 Omics: {omic_label} | Species: {species_name}", expanded=True):
                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown("**1. Prepare Metadata**")
                    csv_buffer = io.StringIO()
                    # bioStream reads Sample_ID and expects GEX for the RNA arm of 10x libraries.
                    export_df = sub_df.rename(columns={'Sample': 'Sample_ID'}).copy()
                    if workflow_name in ('scRNA', 'scMultiome'):
                        export_df['Library_type'] = export_df['Library_type'].replace({'RNA': 'GEX'})
                    if workflow_name == 'ChIP':
                        # The web result identifies controls by GSM; bioStream joins on Sample_ID.
                        sample_ids = dict(zip(export_df['GSM_ID'], export_df['Sample_ID']))
                        export_df['Control_ID'] = export_df['Control_ID'].replace(sample_ids)
                    export_df.to_csv(csv_buffer, index=False)
                    st.download_button(
                        label=f"📥 Download metadata_{ref_version}_{workflow_name}.csv",
                        data=csv_buffer.getvalue(),
                        file_name=f"metadata_{ref_version}_{workflow_name}.csv",
                        mime="text/csv",
                        key=f"dl_{workflow_name}_{ref_version}"
                    )

                    st.markdown("**2. Reference Genome Status**")
                    if is_supported:
                        st.success(f"✅ Matched standard library: {ref_version}")
                        st.markdown("""
                        <p style='font-size: 0.8rem; color: #666; margin-top: -10px;'>
                        💡 Note: Please ensure the genome file path (/path/to/your/genomes) contains <b>GRCh38/</b> or <b>mm10/</b> subdirectories.
                        </p>
                        """, unsafe_allow_html=True)

                    else:
                        st.error(f"❌ {species_name} is currently not supported")
                        st.warning("Please manually build index and modify --species parameter")

                    st.link_button("Index Building Guide 📖", "https://github.com/JiekaiLab/bioStream")

                with col2:
                    genomes_base_path = "/path/to/your/genomes"
                    st.markdown("**3. Execute Analysis Command**")
                    # Dynamically generate command, add --genomes_base
                    nf_command = f"""
# Runtime: {species_name} | {workflow_name}
nextflow run JiekaiLab/bioStream/workflows/{workflow_name} \\
    --input_csv metadata_{ref_version}_{workflow_name}.csv \\
    --species {ref_version} \\
    --genomes_base {genomes_base_path} \\
    --outdir ./results_{ref_version}_{workflow_name} \\
    -profile docker \\
    -resume
                    """.strip()
                    st.code(nf_command, language="bash")

    # --- 3. Analysis environment configuration (UI) ---
    with st.expander(f"🛠️  [bioStream](https://github.com/JiekaiLab/bioStream) Environment Configuration", expanded=True):
        st.markdown("""
        Before running the generated commands, ensure your execution server meets the following conditions:
        * **Basic Environment**: [Nextflow](https://www.nextflow.io/) (>=22.10.1) is installed
        * **Container Support**: [Docker](https://www.docker.com/) or [Singularity](https://apptainer.org/) is installed
        * **Reference Index**: You have reference genome index files per [bioStream specifications](https://github.com/JiekaiLab/bioStream)
        """)
