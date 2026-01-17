"""Extract data from PostgreSQL databases with incremental support."""

import hashlib
from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from src.config.logging_config import get_logger
from src.ingestion.base import DataSource, Document

logger = get_logger(__name__)


class DatabaseExtractor(DataSource):
    """Extract documents from PostgreSQL using SQLAlchemy async."""

    def __init__(
        self,
        connection_url: str,
        query: str | None = None,
        table: str | None = None,
        text_columns: list[str] | None = None,
        timestamp_column: str | None = None,
        batch_size: int = 1000,
    ) -> None:
        self.connection_url = connection_url
        self.query = query
        self.table = table
        self.text_columns = text_columns or ["content"]
        self.timestamp_column = timestamp_column
        self.batch_size = batch_size
        self._engine = None

    async def connect(self) -> None:
        self._engine = create_async_engine(self.connection_url, pool_size=5)
        logger.info("database_connected", url=self.connection_url.split("@")[-1])

    async def close(self) -> None:
        if self._engine:
            await self._engine.dispose()
            self._engine = None

    def _build_query(self, since: datetime | None = None) -> str:
        if self.query:
            base = self.query
        elif self.table:
            columns = ", ".join(self.text_columns)
            base = f"SELECT {columns} FROM {self.table}"
        else:
            raise ValueError("Either query or table must be provided")

        if since and self.timestamp_column:
            where_clause = f"{self.timestamp_column} > :since"
            if "WHERE" in base.upper():
                base += f" AND {where_clause}"
            else:
                base += f" WHERE {where_clause}"

        return base + f" LIMIT :batch_size OFFSET :offset"

    async def extract(self, since: datetime | None = None, **kwargs: Any) -> list[Document]:
        assert self._engine is not None
        documents: list[Document] = []
        offset = 0

        async with AsyncSession(self._engine) as session:
            while True:
                query = self._build_query(since)
                params: dict[str, Any] = {"batch_size": self.batch_size, "offset": offset}
                if since:
                    params["since"] = since

                result = await session.execute(text(query), params)
                rows = result.fetchall()

                if not rows:
                    break

                for row in rows:
                    row_dict = row._asdict() if hasattr(row, "_asdict") else dict(row._mapping)
                    content = " ".join(
                        str(row_dict[col]) for col in self.text_columns if col in row_dict
                    )
                    doc_id = hashlib.sha256(content.encode()).hexdigest()[:16]
                    documents.append(Document(
                        content=content,
                        source=f"db://{self.table or 'query'}",
                        metadata=row_dict,
                        doc_id=doc_id,
                    ))

                offset += self.batch_size
                logger.info("batch_extracted", offset=offset, batch_docs=len(rows))

        logger.info("extraction_complete", total_documents=len(documents))
        return documents

    async def validate(self, documents: list[Document]) -> list[Document]:
        return [doc for doc in documents if doc.content.strip()]
