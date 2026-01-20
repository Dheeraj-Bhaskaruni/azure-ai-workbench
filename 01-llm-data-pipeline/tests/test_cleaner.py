"""Tests for text cleaning pipeline."""

from src.processing.cleaner import (
    TextCleaner,
    normalize_unicode,
    normalize_whitespace,
    remove_control_characters,
    strip_html,
    detect_language,
)


def test_normalize_unicode():
    assert normalize_unicode("\ufb01") == "fi"  # NFKC normalizes ligatures
    assert normalize_unicode("café") == "café"


def test_strip_html():
    result = strip_html("<p>Hello <b>world</b></p>")
    assert result == "Hello world"
    assert "<" not in result


def test_normalize_whitespace():
    result = normalize_whitespace("  hello   world  \n\n\n  foo  ")
    assert result == "hello world\n\nfoo"


def test_remove_control_characters():
    text = "hello\x00world\x01test\n"
    result = remove_control_characters(text)
    assert "\x00" not in result
    assert "\n" in result  # newlines preserved
    assert "helloworld" in result.replace("\n", "")


def test_detect_language():
    lang, conf = detect_language("This is an English sentence with enough words to detect.")
    assert lang == "en"
    assert conf > 0


def test_cleaner_full_pipeline():
    cleaner = TextCleaner(min_length=5)
    result = cleaner.clean("<p>  Hello   world!  </p>")
    assert result is not None
    assert "<p>" not in result
    assert "Hello world!" in result


def test_cleaner_filters_short_text():
    cleaner = TextCleaner(min_length=100)
    result = cleaner.clean("Short text")
    assert result is None


def test_cleaner_batch():
    cleaner = TextCleaner(min_length=5)
    texts = ["<b>Hello world!</b>", "Hi", "This is a longer piece of clean text."]
    results = cleaner.clean_batch(texts)
    assert len(results) == 2  # "Hi" filtered by min_length
