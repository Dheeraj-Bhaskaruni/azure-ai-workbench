"""Near-duplicate detection using MinHash LSH and exact hash dedup."""

import hashlib
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DeduplicationResult:
    """Result of deduplication operation."""

    original_count: int
    deduplicated_count: int
    duplicates_removed: int
    duplicate_clusters: list[list[int]]


class Deduplicator:
    """Near-duplicate and exact-duplicate detection for text data."""

    def __init__(
        self,
        similarity_threshold: float = 0.85,
        num_perm: int = 128,
        ngram_size: int = 5,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.num_perm = num_perm
        self.ngram_size = ngram_size

    @staticmethod
    def _exact_hash(text: str) -> str:
        """Compute SHA256 hash for exact dedup."""
        normalized = " ".join(text.lower().split())
        return hashlib.sha256(normalized.encode()).hexdigest()

    def _compute_minhash(self, text: str) -> MinHash:
        """Compute MinHash signature for a text."""
        m = MinHash(num_perm=self.num_perm)
        tokens = text.lower().split()
        ngrams = [
            " ".join(tokens[i : i + self.ngram_size])
            for i in range(len(tokens) - self.ngram_size + 1)
        ]
        for ngram in ngrams:
            m.update(ngram.encode("utf-8"))
        return m

    def exact_deduplicate(self, texts: list[str]) -> list[int]:
        """Remove exact duplicates, return indices of unique texts."""
        seen_hashes: set[str] = set()
        unique_indices: list[int] = []
        for i, text in enumerate(texts):
            h = self._exact_hash(text)
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique_indices.append(i)
        logger.info(
            "exact_dedup",
            original=len(texts),
            unique=len(unique_indices),
            removed=len(texts) - len(unique_indices),
        )
        return unique_indices

    def fuzzy_deduplicate(self, texts: list[str]) -> DeduplicationResult:
        """Remove near-duplicates using MinHash LSH."""
        lsh = MinHashLSH(threshold=self.similarity_threshold, num_perm=self.num_perm)
        minhashes: list[MinHash] = []

        for i, text in enumerate(texts):
            mh = self._compute_minhash(text)
            minhashes.append(mh)
            try:
                lsh.insert(str(i), mh)
            except ValueError:
                pass  # Duplicate already inserted

        duplicate_of: dict[int, int] = {}
        clusters: dict[int, list[int]] = {}

        for i, mh in enumerate(minhashes):
            if i in duplicate_of:
                continue
            neighbors = lsh.query(mh)
            neighbor_indices = sorted(int(n) for n in neighbors if int(n) != i)
            for n_idx in neighbor_indices:
                if n_idx not in duplicate_of:
                    duplicate_of[n_idx] = i
            if neighbor_indices:
                clusters[i] = [i] + neighbor_indices

        unique_indices = [i for i in range(len(texts)) if i not in duplicate_of]
        cluster_list = [members for members in clusters.values() if len(members) > 1]

        result = DeduplicationResult(
            original_count=len(texts),
            deduplicated_count=len(unique_indices),
            duplicates_removed=len(texts) - len(unique_indices),
            duplicate_clusters=cluster_list,
        )
        logger.info("fuzzy_dedup", **{
            "original": result.original_count,
            "unique": result.deduplicated_count,
            "removed": result.duplicates_removed,
            "clusters": len(cluster_list),
        })
        return result

    def deduplicate(self, texts: list[str]) -> list[str]:
        """Full deduplication: exact then fuzzy. Returns unique texts."""
        exact_indices = self.exact_deduplicate(texts)
        filtered_texts = [texts[i] for i in exact_indices]

        result = self.fuzzy_deduplicate(filtered_texts)
        unique_indices = set(range(result.original_count)) - {
            idx for cluster in result.duplicate_clusters for idx in cluster[1:]
        }
        return [filtered_texts[i] for i in sorted(unique_indices)]
