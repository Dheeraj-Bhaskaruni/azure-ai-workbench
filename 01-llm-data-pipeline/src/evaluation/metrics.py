"""Evaluation metrics for LLM outputs."""

import re
from collections import Counter

from src.config.logging_config import get_logger

logger = get_logger(__name__)


def exact_match(prediction: str, reference: str, normalize: bool = True) -> float:
    """Check if prediction exactly matches reference."""
    if normalize:
        prediction = _normalize_text(prediction)
        reference = _normalize_text(reference)
    return 1.0 if prediction == reference else 0.0


def f1_token(prediction: str, reference: str) -> float:
    """Compute token-level F1 score."""
    pred_tokens = _normalize_text(prediction).split()
    ref_tokens = _normalize_text(reference).split()

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu_score(prediction: str, references: list[str], max_n: int = 4) -> float:
    """Compute BLEU score using sacrebleu."""
    try:
        import sacrebleu
        result = sacrebleu.sentence_bleu(prediction, references)
        return result.score / 100.0
    except ImportError:
        return _simple_bleu(prediction, references[0], max_n)


def rouge_scores(prediction: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return {
            "rouge1": scores["rouge1"].fmeasure,
            "rouge2": scores["rouge2"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure,
        }
    except ImportError:
        logger.warning("rouge_score not installed, returning zeros")
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def bert_score_metric(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute BERTScore for a batch."""
    try:
        from bert_score import score
        P, R, F1 = score(predictions, references, lang="en", verbose=False)
        return {
            "precision": float(P.mean()),
            "recall": float(R.mean()),
            "f1": float(F1.mean()),
        }
    except ImportError:
        logger.warning("bert-score not installed, returning zeros")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def hallucination_rate(
    predictions: list[str],
    contexts: list[str],
    model_name: str = "cross-encoder/nli-deberta-v3-base",
) -> float:
    """Estimate hallucination rate using NLI entailment model.

    A prediction is considered hallucinated if it is not entailed by the context.
    """
    try:
        from transformers import pipeline
        nli = pipeline("text-classification", model=model_name, device=-1)
        hallucinated = 0
        for pred, ctx in zip(predictions, contexts):
            result = nli(f"{ctx} [SEP] {pred}", truncation=True, max_length=512)
            label = result[0]["label"].lower()
            if "contradiction" in label or "neutral" in label:
                hallucinated += 1
        return hallucinated / len(predictions) if predictions else 0.0
    except Exception as e:
        logger.warning("hallucination_check_failed", error=str(e))
        return -1.0


def _normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(text.split())
    return text


def _simple_bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """Simple BLEU implementation as fallback."""
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens:
        return 0.0

    import math
    scores = []
    for n in range(1, max_n + 1):
        pred_ngrams = Counter(
            tuple(pred_tokens[i:i + n]) for i in range(len(pred_tokens) - n + 1)
        )
        ref_ngrams = Counter(
            tuple(ref_tokens[i:i + n]) for i in range(len(ref_tokens) - n + 1)
        )
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in pred_ngrams.items())
        total = sum(pred_ngrams.values())
        scores.append(clipped / total if total > 0 else 0.0)

    if any(s == 0 for s in scores):
        return 0.0

    log_avg = sum(math.log(s) for s in scores) / len(scores)
    bp = min(1.0, math.exp(1 - len(ref_tokens) / len(pred_tokens))) if pred_tokens else 0.0
    return bp * math.exp(log_avg)
