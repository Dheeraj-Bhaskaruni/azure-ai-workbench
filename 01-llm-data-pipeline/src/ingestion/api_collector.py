"""Generic API data collector with pagination, auth, and schema validation."""

import hashlib
from enum import Enum
from typing import Any

import httpx
from pydantic import BaseModel

from src.config.logging_config import get_logger
from src.ingestion.base import DataSource, Document

logger = get_logger(__name__)


class AuthType(str, Enum):
    NONE = "none"
    API_KEY = "api_key"
    BEARER = "bearer"


class PaginationType(str, Enum):
    OFFSET = "offset"
    CURSOR = "cursor"
    PAGE = "page"


class APIConfig(BaseModel):
    base_url: str
    endpoint: str
    auth_type: AuthType = AuthType.NONE
    auth_value: str = ""
    auth_header: str = "Authorization"
    pagination_type: PaginationType = PaginationType.OFFSET
    page_size: int = 100
    max_pages: int = 100
    content_field: str = "data"
    text_field: str = "text"
    cursor_field: str = "next_cursor"
    total_field: str = "total"
    rate_limit_per_second: float = 10.0
    timeout: int = 30


class APICollector(DataSource):
    """Collect data from REST APIs with pagination and auth support."""

    def __init__(self, config: APIConfig) -> None:
        self.config = config
        self._client: httpx.AsyncClient | None = None

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.config.auth_type == AuthType.BEARER:
            headers[self.config.auth_header] = f"Bearer {self.config.auth_value}"
        elif self.config.auth_type == AuthType.API_KEY:
            headers[self.config.auth_header] = self.config.auth_value
        return headers

    async def connect(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers=self._build_headers(),
            timeout=self.config.timeout,
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _fetch_page(self, params: dict[str, Any]) -> dict[str, Any]:
        assert self._client is not None
        response = await self._client.get(self.config.endpoint, params=params)
        response.raise_for_status()
        return response.json()

    def _build_pagination_params(self, page: int, cursor: str | None) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": self.config.page_size}
        match self.config.pagination_type:
            case PaginationType.OFFSET:
                params["offset"] = page * self.config.page_size
            case PaginationType.PAGE:
                params["page"] = page + 1
            case PaginationType.CURSOR:
                if cursor:
                    params["cursor"] = cursor
        return params

    def _extract_records(self, data: dict[str, Any]) -> list[dict]:
        content = data
        for key in self.config.content_field.split("."):
            if isinstance(content, dict):
                content = content.get(key, [])
        return content if isinstance(content, list) else []

    async def extract(self, **kwargs: Any) -> list[Document]:
        documents: list[Document] = []
        cursor: str | None = None

        for page in range(self.config.max_pages):
            params = self._build_pagination_params(page, cursor)
            try:
                data = await self._fetch_page(params)
            except httpx.HTTPStatusError as e:
                logger.error("api_fetch_error", page=page, status=e.response.status_code)
                break

            records = self._extract_records(data)
            if not records:
                break

            for record in records:
                text = record.get(self.config.text_field, "")
                if text:
                    doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
                    documents.append(Document(
                        content=str(text),
                        source=f"{self.config.base_url}{self.config.endpoint}",
                        metadata={"page": page, "record": record},
                        doc_id=doc_id,
                    ))

            if self.config.pagination_type == PaginationType.CURSOR:
                cursor = data.get(self.config.cursor_field)
                if not cursor:
                    break

            total = data.get(self.config.total_field, float("inf"))
            if len(documents) >= total:
                break

        logger.info("api_collection_complete", documents=len(documents))
        return documents

    async def validate(self, documents: list[Document]) -> list[Document]:
        return [doc for doc in documents if doc.content.strip()]
