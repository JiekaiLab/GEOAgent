import streamlit as st
from modules.llm import identify_gsm_omics
from components.ui_widgets import get_full_samples_data, render_search_section, render_gse_details, run_download_logic, show_pipeline_command_area
from config.config import Config
import warnings
# Ignore specific warnings
warnings.filterwarnings("ignore", message="Accessing __path__ from .*")

cfg = Config()

# 1. Basic Configuration
st.set_page_config(page_title="GEO-Agent Platform", layout="wide")

# 2. State Initialization (prevents state loss)
if 'search_results' not in st.session_state:
    st.session_state.search_results = None
if 'selected_gse' not in st.session_state:
    st.session_state.selected_gse = None
if 'ai_result' not in st.session_state:
    st.session_state.ai_result = None
if 'ai_result_identify_gsm_omics' not in st.session_state:
    st.session_state.ai_result_identify_gsm_omics = None
if "final_df" not in st.session_state:
    st.session_state.final_df = None
if "omics_type" not in st.session_state:
    st.session_state.omics_type = None
if "show_biostream_area" not in st.session_state:
    st.session_state.show_biostream_area = False


# Define callback functions: only trigger update when dropdown selection changes
def update_llm_presets():
    """Callback function: auto-fill when preset selection changes"""
    p = st.session_state.provider_select
    # Preset configuration table: {provider_name: (Base_URL, Model_Name)}
    presets = {
        "DeepSeek": ("https://api.deepseek.com", "deepseek-v4-flash"), #deepseek-chat""
        "MiniMax": ("https://api.minimax.chat/v1", "MiniMax-M2.7"),
        "Kimi (Moonshot)": ("https://api.moonshot.cn/v1", "moonshot-v1-8k"),
        "智谱 AI (GLM)": ("https://open.bigmodel.cn/api/paas/v4", "glm-4"),
        "OpenRouter (GPT/Claude)": ("https://openrouter.ai/api/v1", "anthropic/claude-3-5-sonnet"),
        "通义千问 (DashScope)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
        "Other": ("https://your-api-endpoint", "model-name-here")
    }
    if p in presets:
        st.session_state.base_url, st.session_state.model_name = presets[p]

with st.sidebar:
    st.title("⚙️ LLM Configuration")
    st.caption("Compatible with all OpenAI SDK-format model APIs")

    # 1. Provider dropdown selection
    st.selectbox(
        "Select Provider Preset",
        ["DeepSeek", "MiniMax", "Kimi (Moonshot)", "智谱 AI (GLM)", "通义千问 (DashScope)", "OpenRouter (GPT/Claude)", "Other"],
        #["DeepSeek", "MiniMax","Other"],
        key="provider_select",
        on_change=update_llm_presets
    )

    # 2. Initialization check
    if "base_url" not in st.session_state:
        st.session_state.base_url = "https://api.deepseek.com"
        st.session_state.model_name = "deepseek-v4-flash"

    # 3. Core input fields (manual edits won't be overwritten)
    st.text_input("API Key", value="", type="password", key="api_key")
    st.text_input("Base URL", key="base_url")
    st.text_input("Model Name", key="model_name")
    llm_enabled = bool(st.session_state.get("api_key", "").strip())
    if llm_enabled:
        st.caption("LLM mode enabled: search intent parsing, verification and metadata curation use the configured API.")
    else:
        st.info("Local search is available without an API key: SQLite + vectors + reranking. LLM intent parsing, verification and metadata curation are disabled.")
    st.divider()

    # Search settings
    st.subheader("⚙️ Search Settings")
    top_k = st.slider(
        "Max Results",
        min_value=5,
        max_value=50,
        value=cfg.SEARCH_LIMIT,
        step=5
    )
    st.divider()

    # About section
    st.subheader("ℹ️ About")
    st.markdown("""
    [![GEOAgent GitHub](https://img.shields.io/badge/GitHub-GEOAgent-2b5c8f?logo=github)](https://github.com/JiekaiLab/GEOAgent.git)
    [![bioStream GitHub](https://img.shields.io/badge/GitHub-bioStream-orange?logo=github)](https://github.com/JiekaiLab/bioStream.git)

    **GEOAgent** is an intelligent assistant designed for biomedical researchers to streamline the discovery and analysis of datasets from the GEO database using natural language interaction.

    Features:
    - 🔎 **Smart Search**:
      - Optional LLM-driven Intent Parsing
      - Hybrid Retrieval (SQLite + Vector Similarity)
      - Optional LLM Logical Verification
      - Deep Result Re-ranking
    - 🔌 **Broad API Compatibility**
    - 🏷️ **Instant Dataset Insights**
    - 🧬 **Automated Omics Identification**
    - 🔗 **Automated Relationship Pairing**:
      - Multi-omics modality linkage
      - ChIP-seq Input/IP control matching
    - 📊 **Metadata Standardization**
    - 🚀 **bioStream Integration**

    """)

# --- Main Layout ---
mid_col = st.container()

with mid_col:
    st.title("GEOAgent")
    st.caption("Search and browse local GEO metadata without an API key. Add a key in the sidebar to enable LLM-assisted search and metadata curation.")

    # --- 1. Search Area ---
    render_search_section(top_k)

    # --- 2. Details and Analysis Area ---
    if st.session_state.selected_gse:
        gse_id = st.session_state.selected_gse
        st.divider()

        # A. Get basic data
        with st.container(border=True):
            with st.spinner("Extracting metadata in batch..."):
                data_bundle = get_full_samples_data(gse_id)

            if "error" in data_bundle:
                st.error(data_bundle['error'])
            else:
                details = data_bundle['details']
                full_df = data_bundle['full_df']
                gsm_protocol = data_bundle['gsm_protocol']

                # B. Display details
                render_gse_details(details, full_df)

                # B.1. Omics identification logic
                st.divider()
                st.subheader("🧬 Automated Omics Technology Identification")
                if not llm_enabled:
                    st.caption("Omics identification, sample naming and relationship pairing require an API key. Dataset details remain available in local search mode.")
                if st.button("Identify Omics Technology 🔍", key="run_omics_btn", disabled=not llm_enabled or full_df.empty):
                    api_key = st.session_state.get("api_key")
                    base_url = st.session_state.base_url
                    model_name = st.session_state.model_name
                    if not api_key or not api_key.strip(): st.error("Please enter API Key first")
                    else:
                        with st.spinner(f"Analyzing with {model_name}..."):
                            result = identify_gsm_omics(full_df, details, gsm_protocol,api_key, base_url, model_name)
                            if not isinstance(result, dict) or 'error' in result:
                                st.error(result.get('error', 'Omics identification failed.') if isinstance(result, dict) else 'Omics identification failed.')
                                st.session_state.ai_result_identify_gsm_omics = None
                            else:
                                st.session_state.ai_result_identify_gsm_omics = result

                # B.2. Display identification results and download extraction
                if st.session_state.get('ai_result_identify_gsm_omics'):
                    gsm_map = st.session_state.ai_result_identify_gsm_omics.get('gsm_map', {})
                    full_df['AI_Omics'] = full_df['gsm_id'].map(gsm_map)

                    st.dataframe(full_df[['gsm_id', 'title', 'AI_Omics']], width='stretch', hide_index=True)

                    st.divider()
                    st.subheader("📥 Download Link Extraction")

                    # Create two columns for selecting omics and GSM ID
                    col_sel1, col_sel2 = st.columns(2)

                    with col_sel1:
                        available_omics = [x for x in full_df['AI_Omics'].unique().tolist() if isinstance(x, str) and x]
                        selected_omics = st.multiselect("1. Filter by Omics Type:", options=available_omics, default=available_omics)

                    with col_sel2:
                    # Dynamically update available GSM IDs based on selected omics for better UX
                        current_available_gsms = full_df[full_df['AI_Omics'].isin(selected_omics)]['gsm_id'].unique().tolist()
                        selected_gsms = st.multiselect("2. Filter by GSM ID:", options=current_available_gsms, default=current_available_gsms)

                    # --- 2. Button trigger logic ---
                    if st.button("Generate Download Links 🔗", key="run_download_btn", type="primary", disabled=not llm_enabled):
                        # Run logic and store in session_state
                        # Keep st.status to show the scraping process to user
                        api_key = st.session_state.get("api_key")
                        base_url = st.session_state.base_url
                        model_name = st.session_state.model_name
                        with st.status("Organizing data...", expanded=True):
                            res_df = run_download_logic(
                                full_df,
                                selected_omics,
                                selected_gsms,
                                api_key, base_url, model_name,
                                sample_descriptions=data_bundle['sample_descriptions']
                            )
                            st.session_state.final_df = res_df
                            st.session_state.selected_omics_type = selected_omics

                        # Force refresh page to ensure immediate state update
                        st.rerun()

                    if st.session_state.final_df is not None:
                        st.dataframe(st.session_state.final_df, width='stretch', hide_index=True)

                    # --- 3. Persistent result display (outside button) ---
                    # As long as there's data in state, this section will display regardless of page refresh
                if st.session_state.final_df is not None:
                    st.markdown("---")
                    st.header("🚀 [bioStream](https://github.com/JiekaiLab/bioStream) for Data Download and Preprocessing")
                    with st.container(border=True):
                        st.info("💡 **Current bioStream Support Scope**: The system will automatically check if your data matches the following pipelines.")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("##### ◈ Supported Omics Technology")
                            st.markdown("""
                            - **Single-cell**:  scRNA-seq(10x), scATAC-seq(10x), scMultiome(10x)
                            - **Conventional Bulk**: RNA-seq, ATAC-seq, ChIP-seq
                            """)

                        with col2:
                            st.markdown("##### ◈  Supported Species and Genome Versions")
                            st.markdown("""
                            - **Human**: *Homo sapiens (hg38)*
                            - **Mouse**: *Mus musculus (mm10)*
                            - **Other species and genome versions**: Manually construct per bioStream specifications
                            """)

                        st.caption("✨ **More Pipelines Under Development**: Spatial omics, Methylation, Proteomics, and more coming soon!")

                    if st.button("Run bioStream for Automated Download and Preprocessing 🔗", key="run_bioStream_btn", type="primary"):
                        st.session_state.show_biostream_area = True

                    if st.session_state.show_biostream_area:
                        df = st.session_state.final_df
                        SUPPORTED_OMICS = ["RNA", "scRNA", "ATAC", "scATAC", "ChIP", "scMultiome"]
                        is_supported = df['Type'].isin(SUPPORTED_OMICS)
                        if is_supported.any():
                            show_pipeline_command_area(
                                    st.session_state.final_df,
                                    st.session_state.selected_omics_type
                                    )
                        else:
                            with st.container(border=True):
                                st.warning("🚧 **bioStream Notice**")
                                st.markdown("""
                                The currently identified dataset (omics type or species) is not within the standard support range of **bioStream** automated pipelines.
                                """
                                )
                                st.info("💡 You can still click 'Download Metadata' above and process manually per bioStream specifications.")
