import argparse
from src.core.config import settings
from src.services.ingestion import IngestionService
from src.core.logger import rag_logger

def main():
    """
    Einstiegspunkt für den Aufbau des RAG-Indexes.
    Erlaubt das Überschreiben der Chunking-Parameter und der Splitting-Strategie 
    über Kommandozeilenargumente für Experimente.
    """
    parser = argparse.ArgumentParser(description="Erstellt den FAISS- und BM25-Index aus den Rohdaten.")
    parser.add_argument(
        "--chunk_size", 
        type=int, 
        default=settings.CHUNK_SIZE, 
        help="Größe der Text-Chunks (wirkt nur auf allgemeine Dokumente)"
    )
    parser.add_argument(
        "--chunk_overlap", 
        type=int, 
        default=settings.CHUNK_OVERLAP, 
        help="Überlappung der Chunks"
    )
    parser.add_argument(
        "--force_naive", 
        action="store_true", 
        help="Ignoriert die Dokumentenstruktur und erzwingt rein längenbasiertes Splitting (für Baseline-Experimente)."
    )
    
    args = parser.parse_args()

    # Argumente überschreiben die Konfiguration
    settings.CHUNK_SIZE = args.chunk_size
    settings.CHUNK_OVERLAP = args.chunk_overlap

    rag_logger.info("Starte Ingestion-Pipeline...")
    rag_logger.info(
        f"Parameter: Chunk Size={settings.CHUNK_SIZE}, "
        f"Overlap={settings.CHUNK_OVERLAP}, "
        f"Naive={args.force_naive}"
    )
    
    service = IngestionService()
    
    service.run_ingestion(
        source_dir=settings.SOURCES_DIR,
        force_naive=args.force_naive
    )
    
    rag_logger.info("Ingestion-Pipeline erfolgreich beendet.")

if __name__ == "__main__":
    main()