import time
from fastapi import FastAPI, HTTPException, Request
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# .env laden, bevor irgendeine Service-Instanz Env-Variablen liest
load_dotenv()

from src.core.config import settings
from src.services.retrieval import RetrievalService
from src.services.llm import LLMService
from src.models.chat import ChatRequest, ChatResponse, SourceDocument
from src.core.types import DocCategory
from src.core.logger import rag_logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialisiert ML-Modelle genau einmal pro Server-Start."""
    try:
        retriever = RetrievalService(
            use_reranker=settings.USE_RERANKER, 
            use_hybrid=settings.USE_HYBRID
        )
        llm_service = LLMService()
        
        if settings.USE_SELF_CORRECTION:
            app.state.rag_chain = llm_service.get_self_correcting_chain(retriever)
        else:
            app.state.rag_chain = llm_service.get_rag_chain(retriever)
            
        app.state.is_langgraph = settings.USE_SELF_CORRECTION
    except Exception as e:
        rag_logger.critical(f"Absturz beim Laden von Modell: {e}")
        raise e
    yield
    # Ressourcen freigeben
    app.state.rag_chain = None

app = FastAPI(title="FernUni RAG API", version="1.0.0", lifespan=lifespan)

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: Request, body: ChatRequest):
    if not hasattr(request.app.state, "rag_chain") or request.app.state.rag_chain is None:
        raise HTTPException(status_code=503, detail="Modelle noch nicht bereit.")

    total_start = time.time()
    try:
        if request.app.state.is_langgraph:
            # LangGraph Aufruf
            initial_state = {"question": body.question, "retries": 0}
            output = request.app.state.rag_chain.invoke(initial_state)
            answer_text = output["answer"]
            docs = output["docs"]
        else:
            # Standard Chain Aufruf
            output = request.app.state.rag_chain(body.question)
            answer_text = output["answer"]
            docs = output["docs"]

        source_list = [
            SourceDocument(
                page_content=doc.page_content,
                source=doc.metadata.get("source", "Unbekannt"),
                category=doc.metadata.get("category", DocCategory.GENERAL),
                metadata=doc.metadata
            ) for doc in docs
        ]

        elapsed = round(time.time() - total_start, 2)
        rag_logger.info(f"Antwort in {elapsed}s generiert.")
        rag_logger.info(f"Antwort: {answer_text[:300]}{'...' if len(answer_text) > 300 else ''}")
        return ChatResponse(
            answer=answer_text,
            sources=source_list,
            processing_time=elapsed
        )
    except Exception as e:
        rag_logger.error(f"Inferenz-Fehler: {e}")
        raise HTTPException(status_code=500, detail="Interner Verarbeitungsfehler.")