"""Async web scraper with rate limiting, retry logic, and robots.txt compliance."""

import asyncio
import hashlib
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import aiohttp
from bs4 import BeautifulSoup

from src.config.logging_config import get_logger
from src.ingestion.base import DataSource, Document

logger = get_logger(__name__)


class WebScraper(DataSource):
    """Async web scraper for collecting text data from web sources."""

    def __init__(
        self,
        max_concurrent: int = 5,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: int = 30,
        user_agent: str = "LLMDataPipeline/1.0",
        respect_robots: bool = True,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.user_agent = user_agent
        self.respect_robots = respect_robots
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._session: aiohttp.ClientSession | None = None
        self._robots_cache: dict[str, RobotFileParser] = {}

    async def connect(self) -> None:
        """Create HTTP session."""
        self._session = aiohttp.ClientSession(
            headers={"User-Agent": self.user_agent},
            timeout=aiohttp.ClientTimeout(total=self.timeout),
        )

    async def close(self) -> None:
        """Close HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None

    async def _check_robots(self, url: str) -> bool:
        """Check if URL is allowed by robots.txt."""
        if not self.respect_robots:
            return True
        parsed = urlparse(url)
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        if base_url not in self._robots_cache:
            rp = RobotFileParser()
            robots_url = f"{base_url}/robots.txt"
            try:
                assert self._session is not None
                async with self._session.get(robots_url) as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        rp.parse(text.splitlines())
                    else:
                        rp.allow_all = True
            except Exception:
                rp.allow_all = True
            self._robots_cache[base_url] = rp
        return self._robots_cache[base_url].can_fetch(self.user_agent, url)

    async def _fetch_with_retry(self, url: str) -> str | None:
        """Fetch a URL with exponential backoff retry."""
        assert self._session is not None
        for attempt in range(self.max_retries):
            try:
                async with self._semaphore:
                    async with self._session.get(url) as response:
                        if response.status == 200:
                            return await response.text()
                        if response.status == 429:
                            retry_after = int(response.headers.get("Retry-After", self.retry_delay * (2 ** attempt)))
                            logger.warning("rate_limited", url=url, retry_after=retry_after)
                            await asyncio.sleep(retry_after)
                            continue
                        logger.warning("http_error", url=url, status=response.status)
                        return None
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                delay = self.retry_delay * (2 ** attempt)
                logger.warning("fetch_retry", url=url, attempt=attempt + 1, error=str(e), delay=delay)
                await asyncio.sleep(delay)
        logger.error("fetch_failed", url=url, max_retries=self.max_retries)
        return None

    @staticmethod
    def _extract_text(html: str) -> str:
        """Extract clean text from HTML."""
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    @staticmethod
    def _extract_metadata(html: str, url: str) -> dict:
        """Extract metadata from HTML."""
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        description = ""
        meta_desc = soup.find("meta", attrs={"name": "description"})
        if meta_desc and meta_desc.get("content"):
            description = str(meta_desc["content"])
        return {"title": title, "description": description, "url": url}

    async def _scrape_url(self, url: str) -> Document | None:
        """Scrape a single URL and return a Document."""
        if not await self._check_robots(url):
            logger.info("robots_blocked", url=url)
            return None
        html = await self._fetch_with_retry(url)
        if not html:
            return None
        text = self._extract_text(html)
        if not text:
            return None
        metadata = self._extract_metadata(html, url)
        doc_id = hashlib.sha256(url.encode()).hexdigest()[:16]
        return Document(content=text, source=url, metadata=metadata, doc_id=doc_id)

    async def extract(self, urls: list[str] | None = None, **kwargs) -> list[Document]:
        """Extract documents from provided URLs."""
        if not urls:
            return []
        tasks = [self._scrape_url(url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        documents = []
        for result in results:
            if isinstance(result, Document):
                documents.append(result)
            elif isinstance(result, Exception):
                logger.error("scrape_error", error=str(result))
        logger.info("scrape_complete", total_urls=len(urls), documents_extracted=len(documents))
        return documents

    async def validate(self, documents: list[Document]) -> list[Document]:
        """Filter out documents with insufficient content."""
        valid = [doc for doc in documents if len(doc.content) >= 50]
        logger.info("validation_complete", input=len(documents), valid=len(valid))
        return valid
