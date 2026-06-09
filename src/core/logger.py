import logging
import sys
from src.core.config import settings

def _setup_logger() -> logging.Logger:
    """
    Konfiguriert und liefert den zentralen Logger.
    
    """
    settings.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger("RAG_SYSTEM")
    
    # Verhindert, dass Handler bei Reloads (z.B. in FastAPI) mehrfach angehängt werden
    if not logger.handlers:
        logger.setLevel(logging.DEBUG if settings.DEBUG_MODE else logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s', 
            datefmt='%H:%M:%S'
        )
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        file_handler = logging.FileHandler(settings.LOG_FILE, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Verhindert doppelte Logs durch Weitergabe an den Root-Logger
        logger.propagate = False

    return logger

rag_logger = _setup_logger()