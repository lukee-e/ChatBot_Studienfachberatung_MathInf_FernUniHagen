import os
from typing import TypedDict, List, Dict, Any, Optional
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_mistralai import ChatMistralAI
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from src.core.config import settings
from src.core.types import DocCategory
from src.core.logger import rag_logger


# Aktiver LLM-Modellname — Single Source of Truth fürs Logging (run_config.json).
# Spiegelt den real genutzten Backend-Block in LLMService.__init__ wider.
# Live-Betrieb nutzt das lokale Ollama-Modell aus settings.LLM_MODEL.
# Für Experiment-Läufe via Mistral-API hier auf "open-mistral-nemo" setzen.
ACTIVE_LLM_MODEL = settings.LLM_MODEL


class GraphState(TypedDict):
    """Zustand des Self-Correction-Graphen, der zwischen den Knoten weitergereicht wird."""
    question: str
    context: str
    docs: List[Document]
    answer: str
    retries: int
    # Routing-Signal: wird von grade_node gesetzt, von decide_edge nur gelesen
    should_retry: bool
    # Korrektur-Tracking: werden von grade_node befüllt
    correction_triggered: bool
    wide_search_used: bool               # ob beim Retry mit erweitertem K gesucht wurde
    grader_score: Optional[float]
    grader_reasoning: Optional[str]
    original_answer: Optional[str]          # erste Antwort vor dem Retry
    original_question: Optional[str]        # ursprüngliche Frage vor der Reformulierung
    original_docs: Optional[List[Document]] # Dokumente des Erstlaufs - für RAGAS-Vergleich in der Evaluation
    reformulated_question: Optional[str]    # reformulierte Suchanfrage


class LLMService:
    """
    Antwortgenerierung mit optionalem Self-Correction-Loop.
    Entweder als einfache lineare Pipeline (get_rag_chain) oder als
    LangGraph-Workflow mit Qualitätsprüfung und Re-Retrieval (get_self_correcting_chain).
    """

    def __init__(self, grader_llm=None):
        # LLM-Backend: Ollama (lokal, Live-Betrieb) ODER Mistral-API (nur Experimente).
        # Zum Umschalten den jeweiligen Block aktivieren und ACTIVE_LLM_MODEL oben anpassen.
        self.llm = ChatOllama(
            model=settings.LLM_MODEL,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
            num_predict=settings.LLM_NUM_PREDICT,
            num_ctx=settings.LLM_NUM_CTX,
        )

        # --- Alternative: Mistral Cloud-API (nur für schnellere Experiment-Läufe) ---
        # Zum Aktivieren ACTIVE_LLM_MODEL oben auf "open-mistral-nemo" setzen.
        # Free-Tier-Limit liegt bei 0,5 RPS. 0,45 lässt Puffer; max_bucket_size=1 verhindert Bursts.
        # _mistral_rate_limiter = InMemoryRateLimiter(
        #     requests_per_second=0.45,
        #     check_every_n_seconds=0.1,
        #     max_bucket_size=1,
        # )
        # self.llm = ChatMistralAI(
        #     model=ACTIVE_LLM_MODEL,
        #     api_key=os.getenv("MISTRAL_API_KEY"),
        #     temperature=0,
        #     max_tokens=settings.LLM_NUM_PREDICT,
        #     rate_limiter=_mistral_rate_limiter,
        # )

        # Grader-LLM: wird erst beim ersten Zugriff gebaut. Reine RAG-Pipelines brauchen keinen
        # OPENAI_API_KEY und können so auch ohne .env-Konfiguration starten.
        # Self-Preference-Bias-Hintergrund: Mistral als Grader der eigenen
        # Antwort vergab in Vorversuchen quasi durchgängig 1.0, auch bei
        # nachweislich unbelegten aussagen — daher externes Grader-LLM.
        self._grader_llm_override = grader_llm
        self._grader_llm_cache = None

        self.json_parser = JsonOutputParser()

        self.prompt = ChatPromptTemplate.from_template("""
        Rolle: Du bist ein Studienfachberater der FernUniversität in Hagen im Fachbereich Informatik.

        Aufgabe: Beantworte die studentische Frage präzise und ausschließlich auf Basis des bereitgestellten Kontexts. Der Kontext besteht aus mehreren Ausschnitten — kombiniere relevante Informationen daraus zu einer zusammenhängenden Antwort, auch wenn die Einzelaspekte in verschiedenen Ausschnitten stehen. Deine Antwort folgt immer diesem Aufbau:
        - Erster Satz: direkte Beantwortung der Frage.
        - Danach: belegende Details aus dem Kontext, bei komplexen Antworten als kurze Absätze oder Stichpunkte.
        

        Regeln:
        1. Nutze ausschließlich den Kontext. Erfinde keine Fakten, Beispiele, Kontaktdaten, E-Mail-Adressen, Telefonnummern oder URLs. Fehlt die Info vollständig, antworte: "Dazu liegen mir in den aktuellen Dokumenten leider keine Informationen vor."
        2. Deckt der Kontext nur einen Teil der Frage ab, beantworte diesen Teil und nenne explizit, welcher Aspekt nicht belegt ist.
        3. Zahlen, Fristen, Noten und Paragraphen-Nummern gibst du exakt wie im Kontext wieder — keine Umformulierung, keine Rundung, keine Näherung.
        4. Beziehst du dich auf ein Modul oder einen Paragraphen, nenne die ID in eckigen Klammern (z.B. [Modul 63477] oder [§12]).

        Kontext:
        {context}

        Frage:
        {question}

        Antwort:
        """)

        self.grader_prompt = ChatPromptTemplate.from_template("""
        Aufgabe: Bewerte, ob die Antwort die studentische Frage beantwortet und ob
        sie ausschließlich durch den Kontext belegt ist.

        Frage:
        {question}

        Kontext:
        {context}

        Antwort:
        {answer}

        Regeln:
        1. Jede konkrete Aussage (Zahlen, Fristen, Paragraphen, Modul-IDs, Regelungen, Maßnahmen) muss im Kontext stehen. Nicht belegte Aussagen und allgemeine Handlungsempfehlungen ohne Kontextbezug senken den Score.
        2. Die Antwort muss genau die gestellte Frage beantworten. Eine inhaltlich richtige, aber themenfremde Antwort ist niedrig zu bewerten.
        3. Vergabe: 1.0 wenn beide Kriterien voll erfüllt sind. 0.7-0.9 bei kleineren Lücken. 0.4-0.6 bei teilweise unbelegten Aussagen oder unvollständigem Themenbezug. Unter 0.4 bei überwiegend freier Erfindung oder Themaverfehlung.

        Antworte ausschließlich mit folgendem JSON-Format (kein Markdown, kein Text davor oder danach):
        {{"score": <Zahl zwischen 0.0 und 1.0>, "reasoning": "<ein Satz Begründung>"}}
        """)

        self.reformulate_prompt = ChatPromptTemplate.from_template("""
        Eine Suchanfrage im Dokumentenindex der FernUniversität in Hagen hat keine ausreichende Antwort geliefert.
        Der Index enthält ausschließlich Dokumente der FernUniversität in Hagen (Modulhandbücher, Prüfungsordnungen, FAQs).

        Begründung der Überprüfung: {reasoning}

        Ursprüngliche Frage: {question}

        Formuliere eine alternative, präzisere Suchanfrage für diesen Index.
        Wichtig:
        - Bleibe beim Thema der ursprünglichen Frage.
        - Suche ausschließlich in den zur Verfügung gestellten Dokumenten.
        - Verwende keine anderen Universitäten oder externen Quellen.
        - Antworte nur mit der umformulierten Suchanfrage, ohne Erklärungen.
        """)

    @property
    def grader_llm(self):
        """Lazy-Init des Grader-LLM. Wird erst beim ersten Zugriff
        instanziiert, damit reine RAG-Pipelines (ohne Self-Correction) den
        OPENAI_API_KEY nicht brauchen."""
        if self._grader_llm_cache is None:
            if self._grader_llm_override is not None:
                self._grader_llm_cache = self._grader_llm_override
            else:
                self._grader_llm_cache = ChatOpenAI(
                    model=settings.GRADER_MODEL,
                    temperature=0,
                    request_timeout=60,
                    model_kwargs={"response_format": {"type": "json_object"}},
                )
        return self._grader_llm_cache

    def format_docs(self, docs: List[Document]) -> str:
        """Formatiert die abgerufenen Dokumente mit Metadaten als Kontext-String für das LLM."""
        formatted = []
        for doc in docs:
            cat = doc.metadata.get("category")
            content = doc.page_content.strip()

            if cat == DocCategory.MODULE_HANDBOOK:
                m_id = doc.metadata.get("modul_nr", "N/A")
                title = doc.metadata.get("titel", "Unbekannt")
                formatted.append(f"[Modul {m_id} - {title}]\n{content}")
            elif cat == DocCategory.REGULATION:
                para = doc.metadata.get("paragraph", "N/A")
                formatted.append(f"[§{para}]\n{content}")
            elif cat == DocCategory.FAQ:
                topic = doc.metadata.get("topic", "N/A")
                formatted.append(f"[FAQ: {topic}]\n{content}")
            elif "pruef_info" in doc.metadata.get("source", ""):
                section = doc.metadata.get("section", "N/A")
                titel = doc.metadata.get("titel", "")
                formatted.append(f"[Prüfungsinformation Abschnitt {section}: {titel}]\n{content}")
            else:
                src = doc.metadata.get("source", "Unbekannt")
                formatted.append(f"[Quelle: {src}]\n{content}")

        return "\n\n---\n\n".join(formatted)

    def get_rag_chain(self, retrieval_service) -> Any:
        """Lineare RAG-Pipeline ohne Self-Correction."""
        def run_simple_chain(query: str) -> Dict[str, Any]:
            rag_logger.info(f"RAG-Chain gestartet: '{query}'")
            docs = retrieval_service.search(query)
            context = self.format_docs(docs)
            answer = (self.prompt | self.llm | StrOutputParser()).invoke({
                "context": context,
                "question": query
            })
            return {"answer": answer, "docs": docs}

        return run_simple_chain

    def get_self_correcting_chain(self, retrieval_service) -> Any:
        """
        RAG-Pipeline mit Self-Correction-Loop als LangGraph.
        Nach der Antwortgenerierung bewertet ein Grader die Qualität.
        Liegt der Score unter dem Schwellwert, wird die Anfrage reformuliert
        und einmal neu gesucht.
        """

        def retrieve_node(state: GraphState) -> Dict[str, Any]:
            """Sucht Dokumente für die aktuelle Anfrage.
            Beim Retry (retries > 0) wird mit doppelter(!) Dokumentanzahl gesucht."""
            query = state["question"]
            wide = state.get("retries", 0) > 0
            docs = retrieval_service.search(query, wide=wide)
            return {"docs": docs, "context": self.format_docs(docs), "wide_search_used": wide}

        def generate_node(state: GraphState) -> Dict[str, Any]:
            """Generiert die Antwort auf Basis des aktuellen Kontexts."""
            rag_logger.info("Antwort wird generiert.")
            answer = (self.prompt | self.llm | StrOutputParser()).invoke({
                "context": state["context"],
                "question": state["question"]
            })
            return {"answer": answer}

        def grade_node(state: GraphState) -> Dict[str, Any]:
            """
            Bewertet die Antwort als LangGraph-Knoten.
            Gibt State-Updates zurück.
            """
            if state.get("retries", 0) >= 1:
                # Retry-Limit erreicht, aktuelle Antwort übernehmen
                rag_logger.info("Retry-Limit erreicht.")
                return {"should_retry": False}

            rag_logger.info("Grader läuft.")
            try:
                raw_grade = (self.grader_prompt | self.grader_llm).invoke({
                    "question": state["question"],
                    "context": state["context"],
                    "answer": state["answer"]
                })
                grade_data = self.json_parser.invoke(raw_grade)
                score = float(grade_data.get("score", 1.0))
                reasoning = grade_data.get("reasoning", "Keine Begründung angegeben.")
            except Exception as e:
                rag_logger.warning(f"Grader-Parsing fehlgeschlagen: {e}. Antwort wird akzeptiert.")
                return {"should_retry": False, "correction_triggered": False}

            rag_logger.info(f"Score: {score:.2f} - {reasoning}")

            # Strikt >: ein Score von exakt 0.7 bedeutet laut Grader-Prompt "kleinere Lücken"
            # und soll daher bereits Korrektur auslösen.
            if score > settings.CORRECTION_THRESHOLD:
                return {
                    "should_retry":        False,
                    "correction_triggered": False,
                    "grader_score":        score,
                    "grader_reasoning":    reasoning,
                }

            rag_logger.warning("Score zu niedrig. Anfrage wird reformuliert.")
            new_query = (self.reformulate_prompt | self.llm | StrOutputParser()).invoke({
                "reasoning": reasoning,
                "question":  state["question"]
            })
            new_query = new_query.strip()
            rag_logger.info(f"Neue Anfrage: '{new_query}'")

            # original_docs aus state["docs"] - für den zweiten RAGAS-Lauf in der Evaluation
            return {
                "should_retry":          True,
                "correction_triggered":  True,
                "grader_score":          score,
                "grader_reasoning":      reasoning,
                "original_answer":       state["answer"],
                "original_question":     state["question"],
                "original_docs":         state["docs"],
                "reformulated_question": new_query,
                "question":              new_query,
                "retries":               state.get("retries", 0) + 1,
            }

        def decide_edge(state: GraphState) -> str:
            """Reine Routing-Funktion: liest should_retry aus dem State, mutiert nichts."""
            return "retry" if state.get("should_retry", False) else "end"

        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", retrieve_node)
        workflow.add_node("generate", generate_node)
        workflow.add_node("grade",    grade_node)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "grade")
        workflow.add_conditional_edges(
            "grade",
            decide_edge,
            {"end": END, "retry": "retrieve"}
        )
        return workflow.compile()
