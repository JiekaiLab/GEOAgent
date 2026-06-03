import os
from pathlib import Path

class Config:
    # --- Ollama & Embedding Configuration ---
    #OLLAMA_BASE_URL = "http://ollama-server:11434"
    OLLAMA_BASE_URL = "http://localhost:11434"
    EMBED_MODEL = "nomic-embed-text-v2-moe:latest"

    # --- Vector Database (Chroma) Configuration ---
    CHROMA_PERSIST_DIR = os.path.join(Path(__file__).resolve().parents[1], 'database', 'vector_db', 'chroma_db')
    COLLECTION_NAME = "geo_rag"

    # --- Relational Database (SQLite) Configuration ---
    DB_PATH = os.path.join(Path(__file__).resolve().parents[1], 'database', 'sqlite_db', 'geo_sequencing.db')

    # --- Reranker Model ---
    RERANKER_MODEL_PATH = os.path.join(Path(__file__).resolve().parents[1], 'database', 'bge-reranker', 'BAAI', 'bge-reranker-v2-m3')

    # --- Search Parameters (optional, for global adjustment) ---
    RAG_TOP_K = 15
    SEARCH_LIMIT = 10
    RERANKER_BATCH_SIZE = 20
    RERANKER_MAX_LENGTH = 1024
    # -------------------- GSE / GSM Important Fields --------------------
    GSE_IMPORTANT_FIELDS = [
        'title', 'summary', 'overall_design'
    ]

    GSM_IMPORTANT_FIELDS = [
        'title', 'source_name', 'organism', 'molecule',
        'description', 'platform_id', 'treatment_protocol',
        'growth_protocol', 'extract_protocol', 'data_processing'
    ]
