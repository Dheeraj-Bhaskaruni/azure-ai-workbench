"""Dataset analysis: token distributions, vocabulary coverage, and topic clustering.

Provides comprehensive statistical analysis of training datasets to guide
preprocessing and training decisions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from datasets import Dataset

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DatasetStats:
    """Statistical summary of a dataset."""

    num_examples: int = 0
    total_tokens: int = 0
    avg_tokens: float = 0.0
    median_tokens: float = 0.0
    min_tokens: int = 0
    max_tokens: int = 0
    std_tokens: float = 0.0
    p5_tokens: float = 0.0
    p95_tokens: float = 0.0
    token_distribution: Dict[str, int] = field(default_factory=dict)
    vocab_size: int = 0
    vocab_coverage: float = 0.0
    top_tokens: List[Tuple[str, int]] = field(default_factory=list)
    length_distribution: Dict[str, int] = field(default_factory=dict)
    topic_clusters: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_count: int = 0
    language_distribution: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_examples": self.num_examples,
            "total_tokens": self.total_tokens,
            "avg_tokens": round(self.avg_tokens, 2),
            "median_tokens": round(self.median_tokens, 2),
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
            "std_tokens": round(self.std_tokens, 2),
            "p5_tokens": round(self.p5_tokens, 2),
            "p95_tokens": round(self.p95_tokens, 2),
            "vocab_size": self.vocab_size,
            "vocab_coverage": round(self.vocab_coverage, 4),
            "duplicate_count": self.duplicate_count,
        }


class DatasetAnalyzer:
    """Analyze dataset characteristics for fine-tuning preparation."""

    def __init__(
        self,
        tokenizer=None,
        text_column: str = "text",
        max_samples: Optional[int] = None,
    ):
        """Initialize analyzer.

        Args:
            tokenizer: HuggingFace tokenizer (if None, uses whitespace tokenization).
            text_column: Column containing text to analyze.
            max_samples: Maximum number of samples to analyze (for large datasets).
        """
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.max_samples = max_samples

    def analyze(self, dataset: Dataset) -> DatasetStats:
        """Run full analysis on the dataset.

        Args:
            dataset: Input dataset.

        Returns:
            DatasetStats with comprehensive statistics.
        """
        logger.info("analysis_start", num_examples=len(dataset))

        if self.max_samples and len(dataset) > self.max_samples:
            dataset = dataset.shuffle(seed=42).select(range(self.max_samples))

        stats = DatasetStats(num_examples=len(dataset))

        # Token analysis
        token_counts = self._compute_token_counts(dataset)
        stats.total_tokens = sum(token_counts)
        stats.avg_tokens = float(np.mean(token_counts))
        stats.median_tokens = float(np.median(token_counts))
        stats.min_tokens = int(np.min(token_counts))
        stats.max_tokens = int(np.max(token_counts))
        stats.std_tokens = float(np.std(token_counts))
        stats.p5_tokens = float(np.percentile(token_counts, 5))
        stats.p95_tokens = float(np.percentile(token_counts, 95))

        # Length distribution (binned)
        stats.length_distribution = self._compute_length_distribution(token_counts)

        # Vocabulary analysis
        vocab_stats = self._compute_vocab_stats(dataset)
        stats.vocab_size = vocab_stats["vocab_size"]
        stats.vocab_coverage = vocab_stats["coverage"]
        stats.top_tokens = vocab_stats["top_tokens"]

        # Duplicate detection
        stats.duplicate_count = self._count_duplicates(dataset)

        # Topic clustering
        stats.topic_clusters = self._cluster_topics(dataset)

        logger.info(
            "analysis_complete",
            avg_tokens=stats.avg_tokens,
            vocab_size=stats.vocab_size,
            duplicates=stats.duplicate_count,
        )
        return stats

    def _compute_token_counts(self, dataset: Dataset) -> np.ndarray:
        """Compute per-example token counts."""
        counts = []
        for example in dataset:
            text = str(example.get(self.text_column, ""))
            if self.tokenizer:
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                counts.append(len(tokens))
            else:
                counts.append(len(text.split()))
        return np.array(counts)

    def _compute_length_distribution(
        self, token_counts: np.ndarray
    ) -> Dict[str, int]:
        """Bin token counts into length ranges."""
        bins = [0, 64, 128, 256, 512, 1024, 2048, 4096, float("inf")]
        labels = [
            "0-64", "64-128", "128-256", "256-512",
            "512-1024", "1024-2048", "2048-4096", "4096+",
        ]
        hist, _ = np.histogram(token_counts, bins=bins)
        return dict(zip(labels, hist.tolist()))

    def _compute_vocab_stats(self, dataset: Dataset) -> Dict[str, Any]:
        """Compute vocabulary statistics."""
        token_counter: Counter = Counter()

        for example in dataset:
            text = str(example.get(self.text_column, ""))
            if self.tokenizer:
                token_ids = self.tokenizer.encode(text, add_special_tokens=False)
                tokens = [self.tokenizer.decode([t]) for t in token_ids]
            else:
                tokens = text.split()
            token_counter.update(tokens)

        vocab_size = len(token_counter)
        total_tokens = sum(token_counter.values())

        # Compute coverage against tokenizer vocab
        coverage = 1.0
        if self.tokenizer and hasattr(self.tokenizer, "vocab_size"):
            coverage = min(1.0, vocab_size / self.tokenizer.vocab_size)

        return {
            "vocab_size": vocab_size,
            "coverage": coverage,
            "top_tokens": token_counter.most_common(50),
        }

    def _count_duplicates(self, dataset: Dataset) -> int:
        """Count duplicate examples based on text content."""
        seen = set()
        duplicates = 0
        for example in dataset:
            text = str(example.get(self.text_column, ""))[:500]
            if text in seen:
                duplicates += 1
            else:
                seen.add(text)
        return duplicates

    def _cluster_topics(
        self,
        dataset: Dataset,
        n_clusters: int = 10,
        max_features: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Cluster dataset examples into topics using TF-IDF + KMeans.

        Args:
            dataset: Input dataset.
            n_clusters: Number of topic clusters.
            max_features: Maximum TF-IDF features.

        Returns:
            List of cluster descriptions with example counts and top terms.
        """
        try:
            from sklearn.cluster import MiniBatchKMeans
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            logger.warning("sklearn_not_available", msg="Skipping topic clustering")
            return []

        texts = [str(ex.get(self.text_column, ""))[:500] for ex in dataset]

        if len(texts) < n_clusters:
            return []

        vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            max_df=0.95,
            min_df=2,
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
        except ValueError:
            return []

        actual_clusters = min(n_clusters, len(texts))
        kmeans = MiniBatchKMeans(
            n_clusters=actual_clusters,
            random_state=42,
            batch_size=min(1000, len(texts)),
        )
        labels = kmeans.fit_predict(tfidf_matrix)

        feature_names = vectorizer.get_feature_names_out()
        clusters = []

        for i in range(actual_clusters):
            cluster_mask = labels == i
            count = int(cluster_mask.sum())

            # Get top terms for this cluster
            center = kmeans.cluster_centers_[i]
            top_indices = center.argsort()[-10:][::-1]
            top_terms = [feature_names[j] for j in top_indices]

            clusters.append({
                "cluster_id": i,
                "count": count,
                "percentage": round(count / len(texts) * 100, 1),
                "top_terms": top_terms,
            })

        clusters.sort(key=lambda x: x["count"], reverse=True)
        return clusters


def compute_optimal_max_length(
    dataset: Dataset,
    tokenizer,
    text_column: str = "text",
    percentile: float = 95.0,
    round_to: int = 64,
) -> int:
    """Compute optimal max sequence length from dataset statistics.

    Args:
        dataset: Input dataset.
        tokenizer: HuggingFace tokenizer.
        text_column: Column containing text.
        percentile: Percentile of lengths to cover.
        round_to: Round up to nearest multiple.

    Returns:
        Recommended max_seq_length.
    """
    analyzer = DatasetAnalyzer(tokenizer=tokenizer, text_column=text_column)
    counts = analyzer._compute_token_counts(dataset)
    target_length = int(np.percentile(counts, percentile))

    # Round up to nearest multiple
    optimal = ((target_length + round_to - 1) // round_to) * round_to

    logger.info(
        "optimal_max_length",
        percentile=percentile,
        raw=target_length,
        rounded=optimal,
    )
    return optimal
