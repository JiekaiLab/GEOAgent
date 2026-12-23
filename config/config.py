import os
import sys
from pathlib import Path


def _env_path(name: str, default: Path) -> str:
    """Allow local assets to live outside the source checkout."""
    return str(Path(os.environ.get(name) or default).expanduser())


def _env_positive_int(name: str, default: int) -> int:
    value = os.environ.get(name, str(default))
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


_APP_DIR = Path(__file__).resolve().parents[1]
_DATABASE_DIR = Path(_env_path("GEOAGENT_DATABASE_DIR", _APP_DIR / "database")).resolve()
_VECTOR_DIR = _DATABASE_DIR / "vector_db"
_RUNTIME_CHROMA_DIR = _VECTOR_DIR / "runtime" / "chroma_db"
# Prefer a writable runtime copy when one has been prepared.
_CHROMA_DIR = _RUNTIME_CHROMA_DIR if _RUNTIME_CHROMA_DIR.is_dir() else _VECTOR_DIR / "chroma_db"


class Config:
    """Runtime configuration; set GEOAGENT_* variables before starting the app."""

    DATABASE_DIR = str(_DATABASE_DIR)

    # --- Ollama & Embedding Configuration ---
    OLLAMA_BASE_URL = os.environ.get('GEOAGENT_OLLAMA_BASE_URL', 'http://localhost:11434')
    EMBED_MODEL = os.environ.get('GEOAGENT_EMBED_MODEL', 'nomic-embed-text-v2-moe:latest')
    # Must match the query convention for the model used to build the index.
    EMBED_QUERY_PREFIX = os.environ.get('GEOAGENT_EMBED_QUERY_PREFIX', 'search_query: ')

    # --- Vector Database (Chroma) Configuration ---
    CHROMA_PERSIST_DIR = _env_path(
        'GEOAGENT_CHROMA_PERSIST_DIR', _CHROMA_DIR
    )
    COLLECTION_NAME = os.environ.get('GEOAGENT_COLLECTION_NAME', 'geo_rag')

    # --- Relational Database (SQLite) Configuration ---
    DB_PATH = _env_path('GEOAGENT_DB_PATH', _DATABASE_DIR / 'sqlite_db' / 'geo_sequencing.db')

    # --- Reranker Model ---
    RERANKER_MODEL_PATH = _env_path(
        'GEOAGENT_RERANKER_MODEL_PATH', _DATABASE_DIR / 'bge-reranker' / 'BAAI' / 'bge-reranker-v2-m3'
    )
    # Apple Silicon starts conservatively on CPU; MPS is an explicit opt-in.
    RERANKER_DEVICE = os.environ.get(
        'GEOAGENT_RERANKER_DEVICE', 'cpu' if sys.platform == 'darwin' else 'auto'
    ).strip().lower()

    # --- Search Parameters (optional, for global adjustment) ---
    RAG_TOP_K = _env_positive_int('GEOAGENT_RAG_TOP_K', 15)
    SEARCH_LIMIT = _env_positive_int('GEOAGENT_SEARCH_LIMIT', 10)
    RERANKER_BATCH_SIZE = _env_positive_int(
        'GEOAGENT_RERANKER_BATCH_SIZE', 2 if sys.platform == 'darwin' else 20
    )
    RERANKER_MAX_LENGTH = _env_positive_int('GEOAGENT_RERANKER_MAX_LENGTH', 1024)
    # -------------------- GSE / GSM Important Fields --------------------
    GSE_IMPORTANT_FIELDS = [
        'title', 'summary', 'overall_design'
    ]

    GSM_IMPORTANT_FIELDS = [
        'title', 'source_name', 'organism', 'molecule',
        'description', 'platform_id', 'treatment_protocol',
        'growth_protocol', 'extract_protocol', 'data_processing'
    ]
