"""Document loaders for PDF, DOCX, HTML, Markdown, and plain text files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import markdown as md_lib
from bs4 import BeautifulSoup
from docx import Document as DocxDocument

from src.config.logging_config import get_logger
from src.ingestion.models import Document, DocumentMetadata, DocumentType

logger = get_logger(__name__)


class DocumentLoader:
    """Unified document loader that dispatches by file extension."""

    EXTENSION_MAP: dict[str, DocumentType] = {
        ".pdf": DocumentType.PDF,
        ".docx": DocumentType.DOCX,
        ".html": DocumentType.HTML,
        ".htm": DocumentType.HTML,
        ".md": DocumentType.MARKDOWN,
        ".markdown": DocumentType.MARKDOWN,
        ".txt": DocumentType.TEXT,
    }

    def load(self, path: str | Path, metadata: Optional[DocumentMetadata] = None) -> Document:
        """Load a document from disk.

        Args:
            path: File system path to the document.
            metadata: Optional pre-filled metadata.

        Returns:
            A Document with extracted text content and metadata.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        suffix = path.suffix.lower()
        doc_type = self.EXTENSION_MAP.get(suffix)
        if doc_type is None:
            raise ValueError(f"Unsupported file extension: {suffix}")

        loader_fn = {
            DocumentType.PDF: self._load_pdf,
            DocumentType.DOCX: self._load_docx,
            DocumentType.HTML: self._load_html,
            DocumentType.MARKDOWN: self._load_markdown,
            DocumentType.TEXT: self._load_text,
        }[doc_type]

        content, extra_meta = loader_fn(path)

        if metadata is None:
            metadata = DocumentMetadata()
        metadata.source = str(path)
        metadata.document_type = doc_type
        if extra_meta.get("title"):
            metadata.title = metadata.title or extra_meta["title"]
        if extra_meta.get("author"):
            metadata.author = metadata.author or extra_meta["author"]
        if extra_meta.get("page_count"):
            metadata.page_count = extra_meta["page_count"]

        logger.info("document_loaded", path=str(path), doc_type=doc_type.value, chars=len(content))
        return Document(content=content, metadata=metadata)

    def load_directory(
        self,
        directory: str | Path,
        recursive: bool = True,
        extensions: Optional[list[str]] = None,
    ) -> list[Document]:
        """Load all supported documents from a directory.

        Args:
            directory: Path to directory.
            recursive: Whether to search subdirectories.
            extensions: Optional list of extensions to filter (e.g., [".pdf", ".md"]).

        Returns:
            List of loaded documents.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        allowed = set(extensions) if extensions else set(self.EXTENSION_MAP.keys())
        pattern = "**/*" if recursive else "*"

        docs: list[Document] = []
        for file_path in sorted(directory.glob(pattern)):
            if file_path.is_file() and file_path.suffix.lower() in allowed:
                try:
                    docs.append(self.load(file_path))
                except Exception:
                    logger.exception("load_failed", path=str(file_path))
        return docs

    # ── Private loaders ─────────────────────────────────────────────────

    @staticmethod
    def _load_pdf(path: Path) -> tuple[str, dict[str, object]]:
        doc = fitz.open(str(path))
        pages: list[str] = []
        for page in doc:
            pages.append(page.get_text("text"))
        content = "\n\n".join(pages)
        meta: dict[str, object] = {
            "page_count": len(doc),
            "title": doc.metadata.get("title") if doc.metadata else None,
            "author": doc.metadata.get("author") if doc.metadata else None,
        }
        doc.close()
        return content, meta

    @staticmethod
    def _load_docx(path: Path) -> tuple[str, dict[str, object]]:
        doc = DocxDocument(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        content = "\n\n".join(paragraphs)
        core = doc.core_properties
        meta: dict[str, object] = {
            "title": core.title if core.title else None,
            "author": core.author if core.author else None,
        }
        return content, meta

    @staticmethod
    def _load_html(path: Path) -> tuple[str, dict[str, object]]:
        raw = path.read_text(encoding="utf-8")
        soup = BeautifulSoup(raw, "html.parser")
        # Remove script and style tags
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        title_tag = soup.find("title")
        meta: dict[str, object] = {
            "title": title_tag.get_text(strip=True) if title_tag else None,
        }
        return text, meta

    @staticmethod
    def _load_markdown(path: Path) -> tuple[str, dict[str, object]]:
        raw = path.read_text(encoding="utf-8")
        html = md_lib.markdown(raw)
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        # Try to extract title from first heading
        title: Optional[str] = None
        heading = re.match(r"^#\s+(.+)$", raw, re.MULTILINE)
        if heading:
            title = heading.group(1).strip()
        return text, {"title": title}

    @staticmethod
    def _load_text(path: Path) -> tuple[str, dict[str, object]]:
        content = path.read_text(encoding="utf-8")
        return content, {}
