"""Tests for evaluation metrics."""

from src.evaluation.metrics import exact_match, f1_token, _simple_bleu


def test_exact_match_identical():
    assert exact_match("hello world", "hello world") == 1.0


def test_exact_match_different():
    assert exact_match("hello", "world") == 0.0


def test_exact_match_normalization():
    assert exact_match("The Answer", "the answer") == 1.0


def test_f1_token_identical():
    assert f1_token("the cat sat on the mat", "the cat sat on the mat") == 1.0


def test_f1_token_partial():
    score = f1_token("the cat sat", "the cat sat on the mat")
    assert 0.0 < score < 1.0


def test_f1_token_no_overlap():
    assert f1_token("hello world", "foo bar") == 0.0


def test_f1_token_empty():
    assert f1_token("", "") == 1.0


def test_simple_bleu():
    pred = "the cat is on the mat"
    ref = "the cat is on the mat"
    score = _simple_bleu(pred, ref)
    assert score > 0.9


def test_simple_bleu_different():
    score = _simple_bleu("hello there", "completely different sentence here")
    assert score < 0.5
