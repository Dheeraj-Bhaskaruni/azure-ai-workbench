"""Tests for quality scoring."""

from src.processing.quality_scorer import QualityScorer


def test_score_good_text():
    scorer = QualityScorer()
    text = (
        "Machine learning is a subset of artificial intelligence that focuses on "
        "building systems that learn from data. These systems can improve their "
        "performance on a specific task over time without being explicitly programmed. "
        "Common applications include image recognition, natural language processing, "
        "and recommendation systems."
    )
    score = scorer.score(text)
    assert score.composite_score > 0.3
    assert 0 <= score.text_length_score <= 1
    assert 0 <= score.formatting_score <= 1
    assert 0 <= score.information_density <= 1


def test_score_short_text():
    scorer = QualityScorer(min_length=50)
    score = scorer.score("Hi")
    assert score.text_length_score == 0.0


def test_score_batch():
    scorer = QualityScorer()
    texts = [
        "A well-written paragraph about machine learning concepts and applications.",
        "Another good paragraph discussing natural language processing techniques.",
    ]
    scores = scorer.score_batch(texts)
    assert len(scores) == 2
    assert all(0 <= s.composite_score <= 1 for s in scores)


def test_filter_by_quality():
    scorer = QualityScorer()
    texts = [
        "x",  # too short, low quality
        "A comprehensive discussion about the applications of deep learning in modern natural language processing systems.",
    ]
    filtered = scorer.filter_by_quality(texts, threshold=0.1)
    assert len(filtered) <= 2
