# RAG-Chatbot zur Studienfachberatung

Ein RAG-System (Retrieval-Augmented Generation), das Fragen zum Informatik-Studium
an der FernUniversität in Hagen beantwortet – auf Basis von Modulhandbüchern,
Prüfungsordnungen und allgemeinen Studiumsinfos. Der gesamte Betrieb läuft lokal
über [Ollama](https://ollama.com); ein externer API-Key wird nicht benötigt.

> **Code-Release zur Masterarbeit.** Aus urheberrechtlichen Gründen sind die
> PDF-Quelldokumente (Modulhandbücher, Prüfungsordnungen) und der vorgebaute
> Index **nicht** enthalten. Die öffentlichen Web-Daten (FAQ/Infoseiten) liegen
> als JSON bereits in `data/sources/`. Die PDFs können selbst ergänzt und der
> Index lokal gebaut werden (Schritte 4–5). Bezugshinweise:
> [`data/sources/README.md`](data/sources/README.md).

---

## Schnellstart (lokal)

**Voraussetzungen:** Python 3.12, [Ollama](https://ollama.com), ca. 5 GB freier
Speicher fürs Sprachmodell.

### 1. Virtuelle Umgebung anlegen

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install --no-cache-dir -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Sprachmodell laden

```bash
ollama pull mistral
```

### 3. Konfiguration anlegen

```bash
cp .env.example .env          # Linux/macOS
Copy-Item .env.example .env   # Windows PowerShell
```

Für den lokalen Standardbetrieb sind keine Anpassungen nötig – die `.env` kann
leer bleiben.

### 4. Quelldaten bereitstellen

Die zu durchsuchenden PDFs können nach `data/sources/` gelegt werden (Details und
Bezugsquellen in [`data/sources/README.md`](data/sources/README.md)). Die
Web-Daten (`faq_web.json`, `web_general.json`) sind dort bereits enthalten.

### 5. Index bauen

```bash
python -m scripts.ingest_data
```

> **GPU-Hinweis:** Die Ingestion nutzt automatisch die GPU, falls genug VRAM frei
> ist (sonst CPU-Fallback). Ollama belegt ca. 4,5 GB VRAM – bei knappem Speicher
> sollte Ollama während der Ingestion beendet werden.

### 6. Backend starten

```bash
uvicorn src.api.main:app --reload
```

### 7. Frontend starten (zweites Terminal)

```bash
streamlit run src/ui/streamlit_app.py
```

Die App ist anschließend erreichbar unter **http://localhost:8501**.

---

## Schnellstart (Docker)

**Voraussetzungen:** Docker + Docker Compose. Vorab muss die `.env` angelegt
(Schritt 3) und die PDFs in `data/sources/` bereitgestellt werden (Schritt 4).

```bash
docker compose up --build
docker exec -it rag_ollama ollama pull mistral
docker exec -it rag_api python -m scripts.ingest_data
```

Startet drei Container:

| Container | Dienst | Port |
| --- | --- | --- |
| `rag_ollama` | Ollama LLM-Server | 11434 |
| `rag_api` | FastAPI Backend | 8000 |
| `rag_ui` | Streamlit Frontend | 8501 |

Der Ordner `data/` ist als Volume eingebunden und bleibt beim Neustart erhalten.

**GPU (Nvidia):** In `docker-compose.yml` kann der auskommentierte `deploy`-Block
beim `ollama`-Service aktiviert werden (Nvidia Container Toolkit nötig).

---

## Kernfunktionen

- **Strukturbasierte Ingestion:** Erkennt Dokumenttypen (Modulhandbuch,
  Prüfungsordnung, FAQ, Web) und splittet nach Modul-IDs oder Paragraphen.
- **Hybride Suche:** BM25 (Keyword) und FAISS (Semantik) mit einstellbarer
  RRF-Gewichtung.
- **Reranking:** Cross-Encoder (BGE) zur Relevanzbewertung der Kandidaten.
- **Self-Correction:** LLM-as-a-Judge mit automatischer Reformulierung und
  Re-Retrieval (optional, über `USE_SELF_CORRECTION`).

Feineinstellungen (Modell, Retrieval-Parameter, Pfade) stehen in
[`src/core/config.py`](src/core/config.py).

---

## Projektstruktur

```text
src/
  core/config.py        – Zentrale Konfiguration
  services/ingestion.py – Dokumentverarbeitung und Prozessoren
  services/pdf_layout.py – Layout-basierte Markdown-Extraktion für Modulhandbücher
  services/retrieval.py – Hybride Suche und Reranking
  services/llm.py       – Antwortgenerierung und Self-Correction
  api/main.py           – FastAPI Backend
  ui/streamlit_app.py   – Streamlit Frontend
scripts/
  ingest_data.py        – Index-Aufbau
data/
  sources/              – Quelldaten: Web-JSON enthalten, PDFs selbst ergänzen
  index/                – FAISS-/BM25-Index (wird lokal gebaut)
```
