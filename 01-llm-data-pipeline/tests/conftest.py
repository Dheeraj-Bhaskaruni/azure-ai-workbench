"""Shared pytest fixtures for the LLM Data Pipeline tests."""

import pytest

from src.ingestion.base import Document


@pytest.fixture
def sample_documents() -> list[Document]:
    return [
        Document(content="This is a test document about machine learning.", source="test", doc_id="doc1"),
        Document(content="Natural language processing is a subfield of AI.", source="test", doc_id="doc2"),
        Document(content="Deep learning models require large datasets.", source="test", doc_id="doc3"),
    ]


@pytest.fixture
def sample_texts() -> list[str]:
    return [
        "Machine learning is transforming how we analyze data and make predictions.",
        "Natural language processing enables computers to understand human language.",
        "Deep learning neural networks have achieved remarkable results in computer vision.",
        "Reinforcement learning agents can learn optimal strategies through trial and error.",
    ]


@pytest.fixture
def html_content() -> str:
    return """
    <html><head><title>Test Page</title></head>
    <body>
        <nav>Navigation bar</nav>
        <h1>Main Content</h1>
        <p>This is the main content of the page. It contains important information.</p>
        <p>Contact: john@example.com or call 555-123-4567</p>
        <footer>Footer content</footer>
    </body>
    </html>
    """


@pytest.fixture
def sample_eval_data() -> list[dict]:
    return [
        {"input": "What is ML?", "reference": "Machine learning is a branch of AI."},
        {"input": "What is NLP?", "reference": "NLP is natural language processing."},
    ]
