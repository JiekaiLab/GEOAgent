import streamlit as st
import os
import pandas as pd
from modules.database import GseSqliteManager, GseVectorManager
from modules.reranker import BioReranker
from modules.llm import expand_search_intent, filter_candidates_by_gse_id, identify_gsm_omics, generate_sample_names, analyze_chipseq_design
from config.config import Config as cfg
from pathlib import Path
import re
import io
import time
import json
from typing import Dict, List, Any, Optional

# ==========================================================
# 1. Dataset retrieval for user requirements
# ==========================================================
def search(
    search_term: str,
    limit: int,
    api_key: str,
    base_url: str,
    model_name: str
) -> List[Dict[str, Any]]:
    """
    Complete integrated search function with real-time progress status
    """
    # 1. Preparation: Initialize database and components
    sql_db = GseSqliteManager(cfg.DB_PATH)
    vec_db = GseVectorManager(cfg)
    reranker = BioReranker(cfg)

    # Define step metadata
    steps = {
        1: {"name": f"🧠 {model_name} Intent Parsing", "time": None, "state": "waiting"},
        2: {"name": "📂 Sqlite Keyword Search", "time": None, "state": "waiting"},
        3: {"name": "🧬 Vector Semantic Search", "time": None, "state": "waiting"},
        4: {"name": f"🔍 {model_name} Logical Filtering", "time": None, "state": "waiting"},
        5: {"name": "🔝 Reranker Deep Ranking", "time": None, "state": "waiting"}
    }

    # Create empty placeholder for loop refresh
    status_placeholder = st.empty()

    def render_ui():
        """Local function: Re-render UI based on steps dictionary"""
        with status_placeholder.container():
            for i, info in steps.items():
                if info["state"] == "running":
                    icon = "⏳"
                    color = "blue"
                elif info["state"] == "done":
                    icon = "✅"
                    color = "green"
                else:
                    icon = "⚪"
                    color = "gray"

                time_str = f" **({info['time']:.2f}s)**" if info["time"] is not None else ""
                st.markdown(f"{icon} :{color}[[{i}/5] {info['name']}{time_str}]")

    # --- Step 1: Intent parsing ---
    steps[1]["state"] = "running"
    render_ui()
    t_start = time.perf_counter()

    result = expand_search_intent(search_term, api_key, base_url, model_name)

    # Core modification: Add UI hints here
    if "error" in result or not result.get("search_string"):
        # Can add a suffix to steps description or use st.info directly
        steps[1]["name"] += " (Degraded to basic mode due to API config or parsing issues)"
        # Use st.info to alert user, it appears outside the status container, very prominent
        st.info("💡 **Note**: Currently using basic search due to API config or parsing issues. Enable intelligent model for more precise semantic expansion.", icon="ℹ️")

    steps[1]["time"] = time.perf_counter() - t_start
    steps[1]["state"] = "done"

    # --- Step 2: SQL search ---
    steps[2]["state"] = "running"
    render_ui()
    t_start = time.perf_counter()

    fts_results = sql_db.search_integrated_smart(result, search_term, limit)
    gse_id_sq = {res['gse_id'] for res in fts_results}

    steps[2]["time"] = time.perf_counter() - t_start
    steps[2]["state"] = "done"

    # --- Step 3: Vector search ---
    steps[3]["state"] = "running"
    render_ui()
    t_start = time.perf_counter()

    gse_id_vec = vec_db.search_semantic_gse_ids(search_term, k=limit)

    steps[3]["time"] = time.perf_counter() - t_start
    steps[3]["state"] = "done"

    # --- Step 4: LLM filtering ---
    steps[4]["state"] = "running"
    render_ui()
    t_start = time.perf_counter()

    gse_id = gse_id_sq | gse_id_vec
    print(gse_id_sq)
    print(gse_id_vec)
    print(gse_id)
    candidates_raw = sql_db.get_gse_details_batch(list(gse_id))
    # Execute the previously discussed GSE_ID list filtering logic
    candidates, is_success = filter_candidates_by_gse_id(search_term, candidates_raw, api_key, base_url, model_name)

    if not is_success:
        steps[4]["name"] += " (Skipped deep filtering due to API response issues)"
        # Same as step 1, give user a hint
        st.info("💡 **Note**: Deep logical filtering encountered an error. Showing preliminary search results. Check network or API configuration for more precise filtering.", icon="ℹ️")

    steps[4]["time"] = time.perf_counter() - t_start
    steps[4]["state"] = "done"

    # --- Step 5: Reranking ---
    steps[5]["state"] = "running"
    render_ui()
    t_start = time.perf_counter()

    ranked_results = []
    if candidates:
        try:
            ranked_results = reranker.rerank(search_term, candidates, top_n=limit)
        except Exception as e:
            st.error(f"Reranking error: {e}")
            ranked_results = candidates[:limit] # Degraded handling

    steps[5]["time"] = time.perf_counter() - t_start
    steps[5]["state"] = "done"
    render_ui() # Final render to ensure all green

    return ranked_results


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

            # --- New: Direct GSE ID search logic ---
            if search_term.upper().startswith("GSE") and len(search_term) < 15:
                # Construct a mock search result directly pointing to this GSE
                st.session_state.search_results = [{
                    'gse_id': search_term.upper(),
                    'title': f'Direct access to {search_term.upper()}',
                    'rerank_score': 10.0,
                    'summary': 'Performing direct ID lookup...'
                }]
            else:
                api_key = st.session_state.get("api_key")
                base_url = st.session_state.base_url
                model_name = st.session_state.model_name
                with st.status(f"Searching for datasets related to '{search_term}'...", expanded=True) as status:
                    results = search(search_term, top_k, api_key, base_url, model_name)
                    status.update(label=f"✅ Search for '{search_term}' completed!", state="complete", expanded=False)
                st.session_state.search_results = results

    # Check if search_results is None (not searched) or empty list (searched but no results)
    if st.session_state.search_results is not None:
        if len(st.session_state.search_results) > 0:
            st.divider()
            st.subheader(f"🎯 Found {len(st.session_state.search_results)} most relevant results:")
            for res in st.session_state.search_results:
                gid = res['gse_id']
                #with st.expander(f"**{gid}**: {res['title'][:80]}...(Rank: {res['score']:.2f})"):
                #with st.expander(f"**{gid}**: {res['matched_gsms'][:80]}"):
                with st.expander(f"**{gid}**: {res['title']} (Score {res['rerank_score']:.2f})"):
                    clean_summary = res.get('summary', '').replace('Â', ' ').strip()
                    st.write(clean_summary)
                    if st.button(f"🎯 Select {gid}", key=f"sel_{gid}"):
                        st.session_state.selected_gse = gid
                        st.session_state.ai_result_identify_gsm_omics = None
                        st.session_state.ai_result = None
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
    db_path = os.path.join(Path(__file__).resolve().parents[1], 'database', 'sqlite_db', 'geo_sequencing.db')
    mgr = GseSqliteManager(db_path)

    # 1. Get GSE details
    details = mgr.get_gse_details(gse_id)
    #print(details)
    if "error" in details:
        mgr.close()
        return details

    # 2. Extract sample list and batch query GSM attributes
    samples_df = pd.DataFrame(details['samples'])
    gsm_ids = samples_df['gsm_id'].tolist()
    batch_attrs = mgr.get_batch_gsm_details(gsm_ids)
    gsm_protocol = mgr.get_representative_gsm_metadata(gsm_ids, fields=["extract_protocol", "data_processing"])
    gsm_protocol = json.dumps(gsm_protocol, indent=2, ensure_ascii=False)
    mgr.close()

    # 3. Merge data and process links
    attr_df = pd.DataFrame.from_dict(batch_attrs, orient='index')
    full_df = samples_df.merge(attr_df, left_on='gsm_id', right_index=True, how='left')
    #full_df['gsm_id2'] = full_df['gsm_id'].apply(
    full_df['gsm_link'] = full_df['gsm_id'].apply(
        lambda x: f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={x}"
    )

    # Store details in DataFrame metadata or return separately
    return {"details": details, "full_df": full_df, "gsm_protocol": gsm_protocol}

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
    publications = details.get('publications', {})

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
                abstract = pub_info.get('abstract', "")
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

def run_download_logic(
    full_df: pd.DataFrame,
    selected_omics: List[str],
    target_gsms: List[str],
    api_key: str,
    base_url: str,
    model_name: str
) -> Optional[pd.DataFrame]:
    """3. Core download link extraction logic (including ChIP-Seq pairing)"""
    target_gsms_df = full_df[full_df['gsm_id'].isin(target_gsms)].copy()
    full_df = full_df[full_df['gsm_id'].isin(target_gsms)].copy()

    if not target_gsms:
        st.warning("Please select at least one sample.")
        return
    # Define sample names:
    with st.spinner(f"🧠 {model_name} Naming samples..."):
        result = generate_sample_names(full_df, api_key, base_url, model_name)
        full_df['Sample'] = full_df['gsm_id'].map(result['gsm_map'])

    # A. ChIP-Seq deep analysis
    chip_design_map = {}
    if any("ChIP-seq" in s for s in selected_omics):
        with st.spinner(f"🧬 {model_name} Analyzing ChIP-Seq Antibody/Control pairing..."):
            chip_samples = target_gsms_df[target_gsms_df['AI_Omics'].str.contains("ChIP-seq", na=False)]
            chip_res = analyze_chipseq_design(chip_samples, api_key, base_url, model_name)
            print(chip_res)
            chip_design_map = {item['gsm_id']: item for item in chip_res}
            print(chip_design_map)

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
                "ATAC-seq": "ATAC",
                "scATAC-seq(10x)": "scATAC",
                "ChIP-seq": "ChIP",
                "scRNA-seq(10x scMultiome)": "scMultiome",
                "scATAC-seq(10x scMultiome)": "scMultiome"
            }

            library_type_map = {
                "RNA-seq": "RNA",
                "scRNA-seq(10x)": "RNA",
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
                    sub_df.to_csv(csv_buffer, index=False)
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
