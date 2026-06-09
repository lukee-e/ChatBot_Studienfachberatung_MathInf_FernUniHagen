import os
import re
import json
import glob
import pickle
from abc import ABC, abstractmethod
from typing import List
from pathlib import Path

import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.config import settings
from src.core.types import DocCategory
from src.core.logger import rag_logger
from src.services.pdf_layout import extract_module_handbook_markdown


def _save_debug_markdown(file_path: Path, md_text: str, subfolder: str) -> None:
    """Speichert den generierten Markdown-Zwischenschritt fürs Debugging."""
    if not settings.DEBUG_MARKDOWN:
        return
    out_dir = Path("logs/markdown_debug") / subfolder
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{file_path.stem}.md"
    out_path.write_text(md_text, encoding="utf-8")
    rag_logger.debug(f"Markdown gespeichert: {out_path}")


class DocumentProcessor(ABC):
    """Basisklasse fürs Dokumenten-Splitting."""
    @abstractmethod
    def process(self, file_path: Path) -> List[Document]:
        """Extrahiert Text aus einer Datei und liefert in Chunks unterteilte Documents zurück."""
        pass


class ModuleHandbookProcessor(DocumentProcessor):
    """Verarbeitung von Modulhandbüchern. Trennt nach Modul-IDs, splittet lange
    Module zusätzlich an Markdown-Sub-Headern oder Absatz-Grenzen.

    Nutzt extract_module_handbook_markdown aus pdf_layout.py statt pymupdf4llm:
    Die Modul-Handbcher sind tabellarisch aufgebaut.

    Frühere Versionen ohne diesen Schritt produzierten Chunks bis 22k
    Zeichen, was Embedding-
    Qualität und RAGAS-Scores zerschossen hat.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n##### ", "\n\n", "\n", ". ", " ", ""]
        )

    def process(self, file_path: Path) -> List[Document]:
        rag_logger.info(f"Handbuch: {file_path.name}")
        md_text = extract_module_handbook_markdown(file_path)
        _save_debug_markdown(file_path, md_text, "modulhandbuch")

        # Trennt am Muster ####<ModulID>, behält die ID als Capture-Group im Ergebnis
        # Muster anpassen, falls sich Dokumentlayout ändern sollte
        documents = []
        parts_fallback = re.split(r'(\n####\s+\d{5}[^\n]*)', md_text)

        for i in range(1, len(parts_fallback), 2):
            modul_marker = parts_fallback[i].strip()
            modul_match = re.search(r'\d{5}', modul_marker)
            modul_id = modul_match.group() if modul_match else "Unbekannt"

            # Titel steht im Layout-Format auf derselben Zeile hinter der ID.
            inline_title_match = re.search(r'\d{5}\s+(.+?)\s*$', modul_marker)
            if inline_title_match:
                titel = inline_title_match.group(1).strip()
                clean_content = parts_fallback[i+1] if i+1 < len(parts_fallback) else ""
            else:
                # Fallback für Markdown mit Titel auf eigener Zeile altes pymupdf4llm-
                # Format
                content_raw = parts_fallback[i+1] if i+1 < len(parts_fallback) else ""
                old_title_match = re.search(r'####\s+(.+)', content_raw)
                titel = old_title_match.group(1).strip() if old_title_match else "Unbekannt"
                clean_content = content_raw[old_title_match.start():] if old_title_match else content_raw

            metadata = {
                "source": file_path.name,
                "category": DocCategory.MODULE_HANDBOOK,
                "modul_nr": modul_id,
                "titel": titel
            }

            # Sub-Splitting nur wenn das Modul zu lang für einen einzelnen Chunk ist.
            if len(clean_content) > self.chunk_size:
                for sub_chunk in self.splitter.split_text(clean_content):
                    documents.append(Document(page_content=sub_chunk, metadata=metadata))
            else:
                documents.append(Document(page_content=clean_content, metadata=metadata))

        return documents


class RegulationProcessor(DocumentProcessor):
    """Verarbeitung von Prüfungsordnungen. Trennt nach Paragraphen."""
    
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def process(self, file_path: Path) -> List[Document]:
        rag_logger.info(f"Ordnung: {file_path.name}")
        md_text = pymupdf4llm.to_markdown(str(file_path))
        _save_debug_markdown(file_path, md_text, "ordnung")

        parts = re.split(r'(?i)(\n+\s*\*\*§\s*\d+[a-z]?\*\*)', md_text)

        documents = []
        for i in range(1, len(parts), 2):
            para_marker = parts[i].strip()
            content = parts[i+1] if i+1 < len(parts) else ""

            para_match = re.search(r'\d+[a-z]?', para_marker)
            para_nr = para_match.group() if para_match else "Unbekannt"

            metadata = {
                "source": file_path.name,
                "category": DocCategory.REGULATION,
                "paragraph": para_nr
            }

            if len(content) > self.chunk_size:
                for sub_chunk in self.splitter.split_text(content):
                    documents.append(Document(page_content=sub_chunk, metadata=metadata))
            else:
                documents.append(Document(page_content=content, metadata=metadata))

        return documents


class FAQProcessor(DocumentProcessor):
    """Verarbeitung von FAQ-JSON-Dateien. Erwartet Frage-Antwort-Paare."""
    
    def process(self, file_path: Path) -> List[Document]:
        rag_logger.info(f"FAQ: {file_path.name}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        documents = []
        if isinstance(data, list):
            for entry in data:
                question = entry.get("question", "")
                answer = entry.get("answer", "")
                topic = entry.get("topic") or entry.get("category", "Allgemein")
                
                content = f"{question}\n{answer}"
                metadata = {
                    "source": file_path.name,
                    "category": DocCategory.FAQ,
                    "topic": topic,
                    "source_url": entry.get("source_url", "")
                }
                documents.append(Document(page_content=content, metadata=metadata))
        return documents


class WebContentProcessor(DocumentProcessor):
    """Verarbeitung von allgemeinen Web-Texten aus JSON-Scrapes."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def process(self, file_path: Path) -> List[Document]:
        rag_logger.info(f"Web-Inhalt: {file_path.name}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        documents = []
        if isinstance(data, list):
            for entry in data:
                text = entry.get("text", "").strip()
                topic = entry.get("topic", "Allgemein")
                source_url = entry.get("source_url", "")
                if not text:
                    continue
                
                for chunk in self.splitter.split_text(text):
                    documents.append(Document(
                        page_content=chunk,
                        metadata={
                            "source": file_path.name,
                            "category": DocCategory.GENERAL,
                            "topic": topic,
                            "source_url": source_url,
                        }
                    ))
        return documents


class PruefInfoProcessor(DocumentProcessor):
    """Verarbeitung von Prüfungsinformationsheften. Trennt nach nummerierten Abschnitten (1.1, 1.2.3 etc.)."""

    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def process(self, file_path: Path) -> List[Document]:
        rag_logger.info(f"Prüfungsinfo: {file_path.name}")
        md_text = pymupdf4llm.to_markdown(str(file_path))
        _save_debug_markdown(file_path, md_text, "pruef_info")

        # Split an Hauptkapiteln (## **N. Titel**) und Sub-Abschnitten (**N.N[.N]** **Titel**)
        split_pattern = r'(\n##\s+\*\*\d+\.\s+.+?\*\*|\n\*\*\d+\.\d+[\d.]*\*\*\s+\*\*.+?\*\*)'
        parts = re.split(split_pattern, md_text)

        documents = []
        for i in range(1, len(parts), 2):
            marker = parts[i].strip()
            content = parts[i+1] if i+1 < len(parts) else ""

            num_match = re.search(r'(\d+[\d.]*)', marker)
            title_parts = re.findall(r'\*\*(.+?)\*\*', marker)
            section_num = num_match.group(1) if num_match else "Unbekannt"
            section_title = " ".join(title_parts).strip()
            section_title = re.sub(r'^\d+[\d.]*\s*', '', section_title).strip()


            metadata = {
                "source": file_path.name,
                "category": DocCategory.GENERAL,
                "section": section_num,
                "titel": section_title
            }

            if len(content) > self.chunk_size:
                for sub_chunk in self.splitter.split_text(content):
                    documents.append(Document(page_content=sub_chunk, metadata=metadata))
            else:
                documents.append(Document(page_content=content, metadata=metadata))

        return documents


class GeneralProcessor(DocumentProcessor):
    """Standard Verarbeitung ohne Struktur-Erkennung (Baseline)."""
    
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def process(self, file_path: Path) -> List[Document]:
        rag_logger.info(f"Allgemein: {file_path.name}")
        md_text = pymupdf4llm.to_markdown(str(file_path))
        _save_debug_markdown(file_path, md_text, "allgemein")
        
        chunks = self.splitter.split_text(md_text)
        return [
            Document(
                page_content=chunk, 
                metadata={"source": file_path.name, "category": DocCategory.GENERAL}
            ) for chunk in chunks
        ]


class IngestionService:
    """Steuert den Ingestion-Prozess, instanziiert Prozessoren und baut Indizes."""
    
    def __init__(self):
        device = settings.resolve_device(min_vram_gb=1.5)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True, 'batch_size': 16}
        )

    def select_processor(self, file_path: Path, force_naive: bool = False) -> DocumentProcessor:
        """Wählt anhand des Dateinamens/Typs den passenden Prozessor."""
        name = file_path.name.lower()
        
        if name.startswith('web_') and name.endswith('.json'):
            return WebContentProcessor()
        elif name.endswith('.json'):
            return FAQProcessor()

        # force_naive erzwingt GeneralProcessor für alle PDFs (für Ablation-Studies)
        if force_naive:
            return GeneralProcessor(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

        if "modul" in name:
            return ModuleHandbookProcessor(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        elif "ordnung" in name or name.startswith("po"):
            return RegulationProcessor(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        elif "pruef_info" in name:
            return PruefInfoProcessor(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

        return GeneralProcessor(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    def run_ingestion(self, source_dir: Path, force_naive: bool = False, index_path: Path = None, strict: bool = False):
        """Liest alle Dokumente, splittet sie und speichert FAISS- und BM25-Index."""
        all_files = list(source_dir.glob("*.pdf")) + list(source_dir.glob("*.json"))
        all_chunks = []

        target_faiss = index_path or settings.FAISS_INDEX_PATH
        # Im Experiment-Modus liegt BM25 IM selben Ordner wie FAISS (nicht daneben!),
        # damit RetrievalService beides aus einem Ordner laden kann. Live-Version nutzt
        # weiterhin den Pfad aus settings.BM25_INDEX_PATH.
        target_bm25 = (target_faiss / "bm25_index.pkl") if index_path else settings.BM25_INDEX_PATH

        rag_logger.info(f"Ingestion Modus: {'NAIVE' if force_naive else 'STRUCTURED'}, strict={strict}")

        for file_path in all_files:
            try:
                processor = self.select_processor(file_path, force_naive=force_naive)
                chunks = processor.process(file_path)

                # Fallback, wenn der Regex bei strukturierten Dokumenten ins Leere läuft
                if len(chunks) == 0 and not isinstance(processor, GeneralProcessor):
                    rag_logger.warning(f"0 Chunks aus {file_path.name} - Trennmuster nicht gefunden.")
                    if not strict:
                        rag_logger.warning(f"Fallback auf GeneralProcessor für: {file_path.name}")
                        fallback_processor = GeneralProcessor(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
                        chunks = fallback_processor.process(file_path)

                all_chunks.extend(chunks)
                rag_logger.info(f"  {len(chunks)} Chunks extrahiert aus {file_path.name}.")
            except Exception as e:
                rag_logger.error(f"Fehler bei {file_path}: {e}")

        if not all_chunks:
            rag_logger.warning("Keine Dokumente erfolgreich verarbeiten können. Index wird nicht erstellt.")
            return

        # Vektor-Index erstellen und speichern
        vectorstore = FAISS.from_documents(all_chunks, self.embeddings)
        target_faiss.parent.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(target_faiss))
        
        # BM25-Index erstellen und speichern
        bm25_retriever = BM25Retriever.from_documents(all_chunks)
        with open(target_bm25, "wb") as f:
            pickle.dump(bm25_retriever, f)
            
        rag_logger.info(f"Index erfolgreich gespeichert in: {target_faiss}")