"""Embedding service with Azure OpenAI and sentence-transformers backends."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from tqdm import tqdm

from src.config.logging_config import get_logger
from src.embedding.cache import EmbeddingCache
from src.embedding.models import EmbeddingConfig, EmbeddingResult

logger = get_logger(__name__)


class EmbeddingService:
    """Wraps Azure OpenAI or sentence-transformer model with batching and caching."""

    def __init__(
        self,
        config: Optional[EmbeddingConfig] = None,
        cache: Optional[EmbeddingCache] = None,
    ) -> None:
        self.config = config or EmbeddingConfig()
        self._cache = cache
        self._openai_client = None
        self._st_model = None

        provider = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
        if provider == "openai":
            azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
            api_key = os.getenv("OPENAI_API_KEY")
            api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
            if azure_endpoint and api_key:
                from openai import AzureOpenAI
                self._openai_client = AzureOpenAI(
                    api_key=api_key,
                    azure_endpoint=azure_endpoint,
                    api_version=api_version,
                )
                logger.info(
                    "embedding_service_initialized",
                    backend="azure_openai",
                    model=self.config.model_name,
                    dimension=self.config.dimension,
                )
            else:
                logger.warning("Azure OpenAI not configured, falling back to sentence-transformers")
                self._init_sentence_transformer()
        else:
            self._init_sentence_transformer()

    def _init_sentence_transformer(self):
        from sentence_transformers import SentenceTransformer
        self._st_model = SentenceTransformer(self.config.model_name, device=self.config.device)
        logger.info(
            "embedding_service_initialized",
            backend="sentence_transformers",
            model=self.config.model_name,
            device=self.config.device,
            dimension=self.config.dimension,
        )

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using Azure OpenAI."""
        response = self._openai_client.embeddings.create(
            model=self.config.model_name,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _embed_st(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using sentence-transformers."""
        vectors = self._st_model.encode(
            texts,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
            batch_size=self.config.batch_size,
        )
        return vectors.tolist() if isinstance(vectors, np.ndarray) else [v.tolist() for v in vectors]

    @property
    def dimension(self) -> int:
        return self.config.dimension

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string.

        Args:
            text: Input text.

        Returns:
            Embedding vector as a list of floats.
        """
        if self._cache and self.config.cache_enabled:
            cached = self._cache.get(text, self.config.model_name)
            if cached is not None:
                return cached

        if self._openai_client:
            result = self._embed_openai([text])[0]
        else:
            result = self._embed_st([text])[0]

        if self._cache and self.config.cache_enabled:
            self._cache.set(text, self.config.model_name, result)

        return result

    def embed_batch(
        self,
        texts: list[str],
        show_progress: bool = True,
    ) -> EmbeddingResult:
        """Embed a batch of texts with caching and progress tracking.

        Args:
            texts: List of input texts.
            show_progress: Whether to show a tqdm progress bar.

        Returns:
            EmbeddingResult containing all vectors and statistics.
        """
        n = len(texts)
        embeddings: list[Optional[list[float]]] = [None] * n
        cached_count = 0
        texts_to_compute: list[tuple[int, str]] = []

        # Check cache
        if self._cache and self.config.cache_enabled:
            cached_results = self._cache.get_batch(texts, self.config.model_name)
            for i, cached_emb in enumerate(cached_results):
                if cached_emb is not None:
                    embeddings[i] = cached_emb
                    cached_count += 1
                else:
                    texts_to_compute.append((i, texts[i]))
        else:
            texts_to_compute = list(enumerate(texts))

        # Compute missing embeddings in batches
        computed_count = 0
        if texts_to_compute:
            indices, compute_texts = zip(*texts_to_compute)
            compute_texts_list = list(compute_texts)
            indices_list = list(indices)

            all_vectors: list[list[float]] = []
            batch_size = self.config.batch_size

            iterator = range(0, len(compute_texts_list), batch_size)
            if show_progress:
                iterator = tqdm(iterator, desc="Embedding", total=(len(compute_texts_list) + batch_size - 1) // batch_size)

            for start in iterator:
                batch = compute_texts_list[start : start + batch_size]
                if self._openai_client:
                    batch_vectors = self._embed_openai(batch)
                else:
                    batch_vectors = self._embed_st(batch)
                all_vectors.extend(batch_vectors)

            # Fill in computed embeddings
            for i, idx in enumerate(indices_list):
                embeddings[idx] = all_vectors[i]
            computed_count = len(all_vectors)

            # Update cache
            if self._cache and self.config.cache_enabled:
                self._cache.set_batch(compute_texts_list, self.config.model_name, all_vectors)

        final_embeddings: list[list[float]] = []
        for emb in embeddings:
            if emb is None:
                final_embeddings.append([0.0] * self.config.dimension)
            else:
                final_embeddings.append(emb)

        logger.info(
            "batch_embedding_complete",
            total=n,
            cached=cached_count,
            computed=computed_count,
        )

        return EmbeddingResult(
            embeddings=final_embeddings,
            model_name=self.config.model_name,
            dimension=self.config.dimension,
            cached_count=cached_count,
            computed_count=computed_count,
        )
