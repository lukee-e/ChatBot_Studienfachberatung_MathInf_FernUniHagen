from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from src.core.types import DocCategory

class ChatRequest(BaseModel):
    """Datenmodell für eingehende Nutzeranfrage an den RAG-Endpunkt."""
    question: str = Field(
        ..., 
        description="Die Frage des Studierenden oder Studieninteressierten.", 
        examples=["z.B. Wie viele ECTS hat das Modul Lineare Optimierung?"]
    )

class SourceDocument(BaseModel):
    """Repräsentiert ein abgerufenes Dokument (Quelle) aus dem Vektor-Index."""
    page_content: str = Field(..., description="Der extrahierte Textausschnitt des Dokuments.")
    source: str = Field(..., description="Der Dateiname oder die URL der Ursprungsquelle.")
    category: DocCategory = Field(..., description="Die Kategorie des Dokuments.")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Zusätzliche Extraktionsdaten (z.B. Paragraphen, Modul-IDs, Themen)."
    )

class ChatResponse(BaseModel):
    """Datenmodell für die Antwort des Chatbots inklusive der verwendeten Quellen."""
    answer: str = Field(..., description="Die vom LLM generierte Antwort.")
    sources: List[SourceDocument] = Field(
        default_factory=list, 
        description="Liste der Dokumente, auf denen die Antwort basiert."
    )
    processing_time: Optional[float] = Field(
        None, 
        description="Gesamtdauer der Anfrage (Retrieval + LLM-Inferenz) in Sekunden."
    )