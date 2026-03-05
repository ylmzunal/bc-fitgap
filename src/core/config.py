import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class AppConfig:
    # Paths
    REPO_PATH: str = os.getenv("REPO_PATH", "/root/bc-fitgap/docs/dynamics365smb-docs")
    DOCS_ROOT_FOLDER: str = "business-central"
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "/root/bc-fitgap/data/chroma_db")
    COLLECTION_NAME: str = "fit_gap_docs"

    # Embedding
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    EMBEDDING_DEVICE: str = "cuda"

    # LLM (vLLM)
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "qwen2.5:32b")
    LLM_API_KEY: str = "dummy"

    # OpenAI (fallback)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")

    # Chunking
    CHUNK_SIZE: int = 2000
    CHUNK_OVERLAP: int = 200

settings = AppConfig()
