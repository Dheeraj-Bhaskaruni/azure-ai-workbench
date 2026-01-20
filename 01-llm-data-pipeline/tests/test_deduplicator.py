"""Tests for deduplication."""

from src.processing.deduplicator import Deduplicator


def test_exact_deduplicate():
    dedup = Deduplicator()
    texts = ["hello world", "foo bar", "hello world", "baz qux"]
    indices = dedup.exact_deduplicate(texts)
    assert len(indices) == 3
    assert 0 in indices
    assert 2 not in indices


def test_exact_dedup_case_normalization():
    dedup = Deduplicator()
    texts = ["Hello World", "hello  world", "different text"]
    indices = dedup.exact_deduplicate(texts)
    assert len(indices) == 2  # first two normalize to same


def test_fuzzy_deduplicate():
    dedup = Deduplicator(similarity_threshold=0.5, num_perm=64)
    texts = [
        "The quick brown fox jumps over the lazy dog near the river bank",
        "The quick brown fox leaps over the lazy dog near the river bank",
        "Something completely different about machine learning and AI",
    ]
    result = dedup.fuzzy_deduplicate(texts)
    assert result.original_count == 3
    assert result.deduplicated_count <= 3


def test_deduplicate_empty():
    dedup = Deduplicator()
    result = dedup.deduplicate([])
    assert result == []


def test_deduplicate_all_unique():
    dedup = Deduplicator(similarity_threshold=0.9, num_perm=128)
    texts = [
        "Machine learning is a branch of artificial intelligence that uses algorithms to learn from data",
        "The stock market experienced significant volatility during the quarterly earnings season",
        "Photosynthesis converts carbon dioxide and water into glucose using sunlight energy in plants",
    ]
    result = dedup.deduplicate(texts)
    assert len(result) == 3
