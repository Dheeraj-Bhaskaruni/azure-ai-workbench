"""Abstract base class for all data sources."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Document:
    """Represents an ingested document."""

    content: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)


class DataSource(ABC):
    """Abstract base class for data sources."""

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to the data source."""

    @abstractmethod
    async def extract(self, **kwargs: Any) -> list[Document]:
        """Extract documents from the data source."""

    @abstractmethod
    async def validate(self, documents: list[Document]) -> list[Document]:
        """Validate extracted documents, returning only valid ones."""

    @abstractmethod
    async def close(self) -> None:
        """Close connection to the data source."""

    async def __aenter__(self) -> "DataSource":
        await self.connect()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()
