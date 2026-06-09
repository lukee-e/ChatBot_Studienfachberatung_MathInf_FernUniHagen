import pickle
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from src.core.config import settings
from src.core.logger import rag_logger

class RetrievalService:
    """
    Enthält die hybride Suchlogik und das Reranking.
    
    Nutzt Reciprocal Rank Fusion (RRF), um die ungebundenen Scores von BM25 
    und die Cosine-Similarity von FAISS mathematisch korrekt zu kombinieren.
    """
    def __init__(self, use_reranker: bool = True, use_hybrid: bool = True, index_dir: Optional[Path] = None):
        """
        index_dir: Wenn gesetzt, werden FAISS und BM25 aus diesem Ordner geladen
        (Experimentier-Modus). Wenn None, gelten die Prod-Pfade aus settings — also
        der Standard für Streamlit, FastAPI und alles, was nicht die Experimentier-Pipeline ist.
        """
        # Embedding/Reranker auf GPU wenn VRAM frei (API-LLM-Modus), sonst CPU
        # (lokales Ollama belegt VRAM -> resolve_device() faellt automatisch auf cpu zurueck).
        device = settings.resolve_device()

        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )

        # FAISS und BM25 liegen im Experiment-Modus im selben Ordner (index_dir/).
        # Produktions-Modus: Pfade aus settings — FAISS kann ein Ordner sein, BM25 ist
        # eine .pkl-Datei auf gleicher Ebene.
        if index_dir is not None:
            faiss_path = Path(index_dir)
            bm25_path  = Path(index_dir) / "bm25_index.pkl"
        else:
            faiss_path = Path(settings.FAISS_INDEX_PATH)
            bm25_path  = Path(settings.BM25_INDEX_PATH)

        rag_logger.info(f"RetrievalService lädt FAISS aus: {faiss_path}")

        self.vectorstore = FAISS.load_local(
            str(faiss_path),
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        k_cand      = settings.RETRIEVAL_K_CANDIDATES
        k_cand_wide = settings.RETRIEVAL_K_CANDIDATES * 2

        faiss_retriever      = self.vectorstore.as_retriever(search_kwargs={"k": k_cand})
        faiss_retriever_wide = self.vectorstore.as_retriever(search_kwargs={"k": k_cand_wide})

        # BM25 und FAISS via RRF kombinieren
        if use_hybrid:
            try:
                with open(bm25_path, "rb") as f:
                    bm25_retriever = pickle.load(f)
                with open(bm25_path, "rb") as f:
                    bm25_retriever_wide = pickle.load(f)
                rag_logger.info(f"RetrievalService lädt BM25 aus: {bm25_path}")
                bm25_retriever.k      = k_cand
                bm25_retriever_wide.k = k_cand_wide

                weights = [settings.BM25_WEIGHT, 1.0 - settings.BM25_WEIGHT]
                self.base_retriever = EnsembleRetriever(
                    retrievers=[bm25_retriever, faiss_retriever], weights=weights
                )
                self.base_retriever_wide = EnsembleRetriever(
                    retrievers=[bm25_retriever_wide, faiss_retriever_wide], weights=weights
                )
            except Exception as e:
                rag_logger.error(f"BM25 Fehler, Fallback auf FAISS: {e}")
                self.base_retriever      = faiss_retriever
                self.base_retriever_wide = faiss_retriever_wide
        else:
            self.base_retriever      = faiss_retriever
            self.base_retriever_wide = faiss_retriever_wide

        # Reranking Pipeline
        # wide_retriever wird beim Self-Correction-Retry genutzt: doppelte Kandidatenmenge
        # aus dem Base-Retriever UND doppeltes top_n nach dem Reranking.
        if use_reranker:
            model = HuggingFaceCrossEncoder(model_name=settings.RERANKER_MODEL, model_kwargs={"device": device})
            compressor      = CrossEncoderReranker(model=model, top_n=settings.RETRIEVAL_K)
            wide_compressor = CrossEncoderReranker(model=model, top_n=settings.RETRIEVAL_K * 2)
            self.retriever      = ContextualCompressionRetriever(
                base_compressor=compressor,      base_retriever=self.base_retriever
            )
            self.wide_retriever = ContextualCompressionRetriever(
                base_compressor=wide_compressor, base_retriever=self.base_retriever_wide
            )
        else:
            # Ohne Reranker base_retriever direkt verwenden. Vorher wurde hier
            # self.vectorstore.as_retriever (FAISS-only) gebaut, wodurch use_hybrid=True
            # in Kombination mit use_reranker=False ohne logging ignoriert wurde.
            # Die Begrenzung auf RETRIEVAL_K erfolgt in search().
            self.retriever      = self.base_retriever
            self.wide_retriever = self.base_retriever_wide

        # Wird in search() benötigt, um den EnsembleRetriever-Output auf finale Dokumentanzahl zu begrenzen.
        self._use_reranker = use_reranker

        # Kurze Meldung zum Pipeline-Aufbau — landet beim Backend-Start
        # genau einmal in logs/rag.log. So lässt sich sehen, dass die
        # USE_RERANKER-Settings tatsächlich so genutzt werden.
        hybrid_status = f"BM25 {settings.BM25_WEIGHT:.2f} + FAISS {1 - settings.BM25_WEIGHT:.2f}" if use_hybrid else "FAISS only"
        if use_reranker:
            rag_logger.info(
                f"Pipeline: Hybrid={hybrid_status} -> Reranker AKTIV "
                f"(model={settings.RERANKER_MODEL}, K_kandidaten={settings.RETRIEVAL_K_CANDIDATES} -> top_n={settings.RETRIEVAL_K})"
            )
        else:
            rag_logger.info(
                f"Pipeline: Hybrid={hybrid_status} -> Reranker AUS "
                f"(direkt top_K={settings.RETRIEVAL_K} vom Base-Retriever)"
            )

    def search(self, query: str, wide: bool = False) -> List[Document]:
        """
        Führt den Abruf durch und gibt Top-K Dokumente zurück.
        wide=True verdoppelt die Dokumentanzahl — wird beim Self-Correction-Retry genutzt.
        """
        retriever = self.wide_retriever if wide else self.retriever
        k_target  = settings.RETRIEVAL_K * 2 if wide else settings.RETRIEVAL_K
        # Hinweis ob die Antwort durch den Reranker geht oder direkt
        # aus dem Base-Retriever kommt.
        rerank_tag = "RERANK" if self._use_reranker else "BASE"
        wide_tag   = " WIDE" if wide else ""
        label = f"Retrieval [{rerank_tag}{wide_tag}] (K={k_target})"
        try:
            docs = retriever.invoke(query)
            # auf k_target begrenzen.
            if not self._use_reranker:
                docs = docs[:k_target]
            rag_logger.info(f"{label} für: '{query}' - {len(docs)} Dokumente")
            for i, doc in enumerate(docs, 1):
                src = doc.metadata.get("source", "?")
                score = doc.metadata.get("relevance_score")
                score_str = f" (Score: {score:.4f})" if score is not None else ""
                rag_logger.info(f"  Rank {i}{score_str}: {src}")
            return docs
        except Exception as e:
            rag_logger.error(f"Suche fehlgeschlagen: {e}")
            return []