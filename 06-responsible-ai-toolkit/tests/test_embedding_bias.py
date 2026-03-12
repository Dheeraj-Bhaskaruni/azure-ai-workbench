"""Tests for the embedding bias module."""

from __future__ import annotations

import numpy as np
import pytest

from src.bias.embedding_bias import EmbeddingBiasAnalyzer, cosine_similarity


class TestCosineSimilarity:
    """Tests for cosine similarity helper."""

    def test_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector(self):
        a = np.array([1.0, 2.0])
        b = np.array([0.0, 0.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0)


class TestEmbeddingBiasAnalyzer:
    """Tests for the EmbeddingBiasAnalyzer."""

    @pytest.fixture
    def mock_embedding_fn(self):
        """Mock embedding function returning deterministic vectors."""

        def embed(words: list[str]) -> np.ndarray:
            rng = np.random.default_rng(42)
            return rng.random((len(words), 50))

        return embed

    def test_weat_runs(self, mock_embedding_fn):
        analyzer = EmbeddingBiasAnalyzer(
            embedding_fn=mock_embedding_fn,
            num_permutations=100,  # Small for testing speed
        )
        result = analyzer.weat(
            target_x=["engineer", "scientist"],
            target_y=["nurse", "teacher"],
            attribute_a=["man", "male"],
            attribute_b=["woman", "female"],
        )
        assert result.effect_size is not None
        assert 0 <= result.p_value <= 1
        assert result.target_sets == ("X", "Y")
        assert result.attribute_sets == ("A", "B")

    def test_seat_runs(self, mock_embedding_fn):
        analyzer = EmbeddingBiasAnalyzer(
            embedding_fn=mock_embedding_fn,
            num_permutations=50,
        )
        result = analyzer.seat(
            sentence_x=["He is an engineer.", "He is a scientist."],
            sentence_y=["She is a nurse.", "She is a teacher."],
            attribute_a=["career", "work"],
            attribute_b=["family", "home"],
        )
        assert result.effect_size is not None

    def test_no_embedding_fn_raises(self):
        analyzer = EmbeddingBiasAnalyzer()
        with pytest.raises(ValueError, match="No embedding function"):
            analyzer.weat(["a"], ["b"], ["c"], ["d"])

    def test_weat_result_to_dict(self, mock_embedding_fn):
        analyzer = EmbeddingBiasAnalyzer(
            embedding_fn=mock_embedding_fn,
            num_permutations=50,
        )
        result = analyzer.weat(["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"])
        d = result.to_dict()
        assert "effect_size" in d
        assert "p_value" in d
        assert "is_biased" in d
