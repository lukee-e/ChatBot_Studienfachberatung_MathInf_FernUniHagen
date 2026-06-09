import torch
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Zentrale Konfiguration für das RAG-System.
    Überschreibbar durch Umgebungsvariablen oder eine .env-Datei.
    """
    # Modelleinstellungen
    LLM_MODEL: str = Field("mistral:latest", description="Lokal verfügbares Ollama-Modell")
    LLM_NUM_PREDICT: int = Field(2048, gt=0, description="Maximale Tokens pro LLM-Antwort.")
    LLM_NUM_CTX: int = Field(8192, gt=0, description="Kontextfenster des LLM in Tokens (Prompt + Antwort).")
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    # Hardware-Steuerung
    DEVICE: str = Field("cuda", description="Device (cuda/cpu)")

    # Pfade
    DATA_DIR: Path = Path("data")
    SOURCES_DIR: Path = Path("data/sources")
    FAISS_INDEX_PATH: Path = Path("data/index/faiss_index.bin")
    BM25_INDEX_PATH: Path = Path("data/index/bm25_index.pkl")

    # Retrieval Parameter
    USE_HYBRID: bool = True
    USE_RERANKER: bool = False
    USE_SELF_CORRECTION: bool = False
    
    # RRF-Gewichtung (Reciprocal Rank Fusion) für lexikalische Suche
    BM25_WEIGHT: float = Field(0.4, ge=0.0, le=1.0)
    
    # Pipelining: Retriever-Kandidaten -> Reranking -> Finaler LLM-Kontext
    RETRIEVAL_K_CANDIDATES: int = Field(20, gt=0)
    RETRIEVAL_K: int = Field(5, gt=0)
    CORRECTION_THRESHOLD: float = Field(0.7, ge=0.0, le=1.0)
    # Grader-LLM für den Self-Correction-Loop.
    GRADER_MODEL: str = Field("gpt-4o-mini", description="OpenAI-Modell für die Qualitätsprüfung der Antwort.")

    # Splitting Parameter (General)
    CHUNK_SIZE: int = Field(2000, gt=0)
    # 20 % Overlap 
    CHUNK_OVERLAP: int = Field(400, ge=0)

    # Logging
    LOG_FILE: Path = Path("logs/rag.log")

    # Debugging
    DEBUG_MODE: bool = True
    DEBUG_MARKDOWN: bool = True

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    def resolve_device(self, min_vram_gb: float = 1.5) -> str:
        """Prüft zur Laufzeit, ob GPU-Speicher ausreicht, andernfalls Fallback auf CPU."""
        if self.DEVICE != "cuda" or not torch.cuda.is_available():
            return "cpu"
        
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_gb = free_bytes / (1024**3)
        if free_gb < min_vram_gb:
            from src.core.logger import rag_logger  # Lazy-Import verhindert zirkulären Import
            rag_logger.warning(f"VRAM kritisch ({free_gb:.1f} GB < {min_vram_gb} GB). Fallback auf CPU.")
            return "cpu"
        return "cuda"

settings = Settings()