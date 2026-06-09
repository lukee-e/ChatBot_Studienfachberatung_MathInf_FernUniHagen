"""
Streamlit-Frontend für den RAG-Chatbot.
Verbindet via HTTP-Requests mit dem FastAPI-Backend.
"""

import os
import sys
from pathlib import Path

import requests
import streamlit as st

# Projekt-Root auf sys.path legen, damit "src" auch beim direkten
# Aufruf via `streamlit run src/ui/streamlit_app.py` importierbar ist.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.config import settings

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/chat")

st.set_page_config(page_title="RAG-Chatbot zur Studienfachberatung", page_icon="🎓", layout="centered")


def format_retrieval_info() -> str:
    """Baut den String für die Anzeige der aktiven Retrieval-Strategie zusammen."""
    parts = []
    if settings.USE_HYBRID:
        bm25_pct = int(settings.BM25_WEIGHT * 100)
        faiss_pct = int((1 - settings.BM25_WEIGHT) * 100)
        parts.append(f"Hybrid (BM25 {bm25_pct}% / FAISS {faiss_pct}%)")
    else:
        parts.append("FAISS (Dense)")
        
    if settings.USE_RERANKER:
        parts.append("+ Cross-Encoder")
    if settings.USE_SELF_CORRECTION:
        parts.append("+ Self-RAG Loop")
    return " ".join(parts)


with st.sidebar:
    st.header("System-Informationen")
    st.markdown(f"**Sprachmodell:** `{settings.LLM_MODEL}`")
    st.markdown(f"**Suchstrategie:**\n{format_retrieval_info()}")

    st.divider()

    if st.button("Chatverlauf löschen", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.info(
        "**Hinweis:** Dieser Bot besitzt kein Langzeitgedächtnis. "
        "Jede Frage wird unabhängig verarbeitet. Bitte wiederhole den Kontext bei Folgefragen."
    )
    st.caption(
        "Disclaimer: Dies ist ein KI-Forschungsprototyp. Antworten erheben keinen "
        "Anspruch auf rechtliche Verbindlichkeit. Bitte offizielle Ordnungen prüfen."
    )


st.title("🎓 FU-SB-I")
st.markdown("### **F**ern**U**ni **S**tudienfach-**B**eratung **I**nformatik")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Bisherigen Chatverlauf rendern
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Quellen anzeigen
        sources = message.get("sources", [])
        if sources:
            with st.expander("Verwendete Quellen anzeigen"):
                for src in sources:
                    source_name = os.path.basename(src.get('source', 'Unbekannt'))
                    content_preview = src.get('page_content', '')
                    st.markdown(f"**{source_name}**:\n_{content_preview}_")


if prompt := st.chat_input("Deine Frage (z.B. 'Wie melde ich mich zur Abschlussarbeit an?'):"):
    
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Durchsuche Modulhandbücher, Prüfungsordnungen und alte Akten im Keller..."):
            try:
                response = requests.post(API_URL, json={"question": prompt}, timeout=300)

                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "Leider konnte keine Antwort generiert werden.")
                    sources = data.get("sources", [])
                    time_taken = data.get("processing_time", 0.0)

                    st.markdown(answer)
                    st.caption(f"Antwort generiert in {time_taken} Sekunden")

                    if sources:
                        with st.expander("Quellen prüfen (Validierung)"):
                            for src in sources:
                                source_name = os.path.basename(src.get('source', 'Unbekannt'))
                                st.markdown(f"**{source_name}**")
                                st.info(src.get('page_content', ''))

                    # In History speichern
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("👍 Hilfreich", key=f"good_{len(st.session_state.messages)}"):
                            st.toast("Danke für das Feedback!")
                    with col2:
                        if st.button("👎 Nicht hilfreich", key=f"bad_{len(st.session_state.messages)}"):
                            st.toast("Danke! Wir werden die Antwort prüfen.")

                else:
                    st.error(f"Fehler bei der API-Anfrage (Status {response.status_code}).")
                    st.code(response.text)

            except requests.exceptions.ConnectionError:
                st.error("Verbindungsfehler: Konnte das Backend nicht erreichen.")
                st.info("Läuft der FastAPI-Server?")
            except Exception as e:
                st.error(f"Ein unerwarteter Fehler ist aufgetreten: {e}")