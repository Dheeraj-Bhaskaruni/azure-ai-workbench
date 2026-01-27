"""Query transformation techniques: expansion, decomposition, and HyDE."""

from __future__ import annotations

from typing import Optional, Protocol

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class LLMCallable(Protocol):
    """Protocol for a callable that sends a prompt to an LLM and returns text."""

    def __call__(self, prompt: str) -> str: ...


def expand_query(query: str, llm: LLMCallable) -> list[str]:
    """Generate multiple query variations using an LLM.

    Args:
        query: Original user query.
        llm: A callable that takes a prompt string and returns generated text.

    Returns:
        List of expanded query variants (including the original).
    """
    prompt = (
        "Generate 3 alternative search queries for the following question. "
        "Return each query on a separate line, without numbering.\n\n"
        f"Original query: {query}\n\n"
        "Alternative queries:"
    )
    response = llm(prompt)
    variants = [line.strip() for line in response.strip().split("\n") if line.strip()]
    # Include original query
    all_queries = [query] + variants[:3]
    logger.info("query_expanded", original=query, variants=len(all_queries))
    return all_queries


def decompose_query(query: str, llm: LLMCallable) -> list[str]:
    """Break a complex query into simpler sub-questions.

    Args:
        query: Complex user query.
        llm: LLM callable.

    Returns:
        List of sub-questions that together answer the original query.
    """
    prompt = (
        "Break the following complex question into 2-4 simpler sub-questions "
        "that can be answered independently. Return each sub-question on a "
        "separate line, without numbering.\n\n"
        f"Complex question: {query}\n\n"
        "Sub-questions:"
    )
    response = llm(prompt)
    sub_questions = [line.strip() for line in response.strip().split("\n") if line.strip()]
    logger.info("query_decomposed", original=query, sub_questions=len(sub_questions))
    return sub_questions if sub_questions else [query]


class HyDE:
    """Hypothetical Document Embeddings (HyDE).

    Generates a hypothetical answer to the query with an LLM, then uses
    the embedding of that answer for retrieval instead of the query itself.
    """

    def __init__(self, llm: LLMCallable, embed_fn: Optional[object] = None) -> None:
        """Initialize HyDE.

        Args:
            llm: LLM callable for generating hypothetical documents.
            embed_fn: Optional embedding function (text -> list[float]).
        """
        self._llm = llm
        self._embed_fn = embed_fn

    def generate_hypothetical_document(self, query: str) -> str:
        """Generate a hypothetical document that would answer the query.

        Args:
            query: User query.

        Returns:
            A hypothetical passage that answers the query.
        """
        prompt = (
            "Write a short, detailed passage (3-5 sentences) that would be the "
            "ideal answer to the following question. Write it as if it were an "
            "excerpt from a product documentation page.\n\n"
            f"Question: {query}\n\n"
            "Passage:"
        )
        response = self._llm(prompt)
        logger.info("hyde_generated", query_len=len(query), response_len=len(response))
        return response.strip()

    def get_embedding(self, query: str) -> list[float]:
        """Generate a hypothetical document and return its embedding.

        Args:
            query: User query.

        Returns:
            Embedding vector of the hypothetical document.

        Raises:
            RuntimeError: If no embedding function was provided.
        """
        if self._embed_fn is None:
            raise RuntimeError("HyDE requires an embed_fn to compute embeddings.")
        hyp_doc = self.generate_hypothetical_document(query)
        embedding: list[float] = self._embed_fn(hyp_doc)  # type: ignore[operator]
        return embedding
