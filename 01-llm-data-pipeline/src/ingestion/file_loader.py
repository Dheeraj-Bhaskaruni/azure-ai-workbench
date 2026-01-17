"""Load data from various file formats."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.logging_config import get_logger
from src.ingestion.base import DataSource, Document

logger = get_logger(__name__)


class FileLoader(DataSource):
    """Load documents from CSV, JSON, JSONL, Parquet, PDF, and DOCX files."""

    def __init__(self, text_column: str = "text") -> None:
        self.text_column = text_column

    async def connect(self) -> None:
        pass

    async def close(self) -> None:
        pass

    def _load_csv(self, path: Path) -> list[Document]:
        df = pd.read_csv(path)
        return self._dataframe_to_documents(df, str(path))

    def _load_json(self, path: Path) -> list[Document]:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            df = pd.DataFrame(data)
            return self._dataframe_to_documents(df, str(path))
        text = data.get(self.text_column, json.dumps(data))
        doc_id = hashlib.sha256(str(text).encode()).hexdigest()[:16]
        return [Document(content=str(text), source=str(path), doc_id=doc_id)]

    def _load_jsonl(self, path: Path) -> list[Document]:
        documents = []
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                text = record.get(self.text_column, json.dumps(record))
                doc_id = hashlib.sha256(str(text).encode()).hexdigest()[:16]
                documents.append(Document(
                    content=str(text), source=str(path), metadata=record, doc_id=doc_id,
                ))
        return documents

    def _load_parquet(self, path: Path) -> list[Document]:
        df = pd.read_parquet(path)
        return self._dataframe_to_documents(df, str(path))

    def _load_pdf(self, path: Path) -> list[Document]:
        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        documents = []
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            if text.strip():
                doc_id = hashlib.sha256(f"{path}:{page_num}".encode()).hexdigest()[:16]
                documents.append(Document(
                    content=text,
                    source=str(path),
                    metadata={"page_number": page_num + 1, "total_pages": len(doc)},
                    doc_id=doc_id,
                ))
        doc.close()
        return documents

    def _load_docx(self, path: Path) -> list[Document]:
        from docx import Document as DocxDocument

        docx = DocxDocument(str(path))
        text = "\n".join(para.text for para in docx.paragraphs if para.text.strip())
        doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
        return [Document(content=text, source=str(path), doc_id=doc_id)]

    def _dataframe_to_documents(self, df: pd.DataFrame, source: str) -> list[Document]:
        documents = []
        for _, row in df.iterrows():
            text = str(row.get(self.text_column, row.to_json()))
            doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
            documents.append(Document(
                content=text, source=source, metadata=row.to_dict(), doc_id=doc_id,
            ))
        return documents

    _loaders = {
        ".csv": "_load_csv",
        ".json": "_load_json",
        ".jsonl": "_load_jsonl",
        ".parquet": "_load_parquet",
        ".pdf": "_load_pdf",
        ".docx": "_load_docx",
    }

    async def extract(self, file_paths: list[str] | None = None, **kwargs: Any) -> list[Document]:
        if not file_paths:
            return []
        documents = []
        for file_path in file_paths:
            path = Path(file_path)
            if not path.exists():
                logger.warning("file_not_found", path=str(path))
                continue
            loader_name = self._loaders.get(path.suffix.lower())
            if not loader_name:
                logger.warning("unsupported_format", path=str(path), suffix=path.suffix)
                continue
            try:
                loader = getattr(self, loader_name)
                docs = loader(path)
                documents.extend(docs)
                logger.info("file_loaded", path=str(path), documents=len(docs))
            except Exception as e:
                logger.error("file_load_error", path=str(path), error=str(e))
        return documents

    async def validate(self, documents: list[Document]) -> list[Document]:
        return [doc for doc in documents if doc.content.strip()]
