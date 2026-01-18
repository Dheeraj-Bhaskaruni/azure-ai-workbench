"""Inter-annotator agreement metrics."""

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


def cohen_kappa(annotator_1: list[int], annotator_2: list[int]) -> float:
    """Compute Cohen's Kappa for two annotators.

    Args:
        annotator_1: Labels from first annotator.
        annotator_2: Labels from second annotator.

    Returns:
        Kappa score in [-1, 1]. 1 = perfect agreement, 0 = chance agreement.
    """
    assert len(annotator_1) == len(annotator_2), "Annotation lists must be same length"
    n = len(annotator_1)
    labels = sorted(set(annotator_1) | set(annotator_2))
    k = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}

    confusion = np.zeros((k, k), dtype=float)
    for a, b in zip(annotator_1, annotator_2):
        confusion[label_to_idx[a]][label_to_idx[b]] += 1

    po = np.trace(confusion) / n  # observed agreement
    row_sums = confusion.sum(axis=1) / n
    col_sums = confusion.sum(axis=0) / n
    pe = float(np.sum(row_sums * col_sums))  # expected agreement

    if pe == 1.0:
        return 1.0
    kappa = (po - pe) / (1 - pe)
    return float(kappa)


def fleiss_kappa(annotations: list[list[int]], num_categories: int | None = None) -> float:
    """Compute Fleiss' Kappa for multiple annotators.

    Args:
        annotations: Matrix where annotations[i][j] is the category assigned
            by annotator j to item i. Use -1 for missing annotations.
        num_categories: Number of distinct categories. Auto-detected if None.

    Returns:
        Kappa score. 1 = perfect agreement, 0 = chance.
    """
    items = np.array(annotations)
    n_items, n_raters = items.shape

    if num_categories is None:
        valid = items[items >= 0]
        num_categories = int(valid.max()) + 1

    # Build count matrix: for each item, count how many raters chose each category
    counts = np.zeros((n_items, num_categories), dtype=float)
    for i in range(n_items):
        for j in range(n_raters):
            if items[i][j] >= 0:
                counts[i][items[i][j]] += 1

    n = np.sum(counts[0])  # number of ratings per item (assuming constant)
    if n <= 1:
        return 0.0

    # P_i: agreement for each item
    p_i = (np.sum(counts ** 2, axis=1) - n) / (n * (n - 1))
    p_bar = float(np.mean(p_i))

    # P_j: proportion of all assignments to each category
    p_j = np.sum(counts, axis=0) / (n_items * n)
    p_e = float(np.sum(p_j ** 2))

    if p_e == 1.0:
        return 1.0
    kappa = (p_bar - p_e) / (1 - p_e)
    return float(kappa)


def krippendorff_alpha(
    annotations: list[list[int | None]],
    level: str = "nominal",
) -> float:
    """Compute Krippendorff's alpha reliability coefficient.

    Args:
        annotations: Matrix where annotations[i][j] is the value assigned
            by annotator j to item i. None for missing values.
        level: Measurement level - 'nominal', 'ordinal', 'interval', or 'ratio'.

    Returns:
        Alpha score. 1 = perfect reliability, 0 = no reliability.
    """
    items = len(annotations)
    if items == 0:
        return 0.0

    # Collect all valid value pairs for each item
    def distance(v1: int, v2: int) -> float:
        if level == "nominal":
            return 0.0 if v1 == v2 else 1.0
        elif level in ("interval", "ratio"):
            return (v1 - v2) ** 2
        elif level == "ordinal":
            return abs(v1 - v2)
        return 0.0 if v1 == v2 else 1.0

    # Observed disagreement
    do_sum = 0.0
    do_count = 0
    all_values: list[int] = []

    for item_annotations in annotations:
        valid = [v for v in item_annotations if v is not None]
        all_values.extend(valid)
        m = len(valid)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                do_sum += distance(valid[i], valid[j])
                do_count += 1

    if do_count == 0:
        return 1.0

    do = do_sum / do_count

    # Expected disagreement
    n = len(all_values)
    de_sum = 0.0
    de_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            de_sum += distance(all_values[i], all_values[j])
            de_count += 1

    if de_count == 0:
        return 1.0

    de = de_sum / de_count

    if de == 0:
        return 1.0

    alpha = 1.0 - do / de
    return float(alpha)


def interpret_agreement(score: float) -> str:
    """Interpret an agreement score."""
    if score < 0:
        return "Less than chance agreement"
    if score < 0.20:
        return "Slight agreement"
    if score < 0.40:
        return "Fair agreement"
    if score < 0.60:
        return "Moderate agreement"
    if score < 0.80:
        return "Substantial agreement"
    return "Almost perfect agreement"
