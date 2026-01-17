"""Text cleaning pipeline with composable cleaning steps."""

import re
import unicodedata

from bs4 import BeautifulSoup
from langdetect import detect, LangDetectException

from src.config.logging_config import get_logger

logger = get_logger(__name__)


def normalize_unicode(text: str) -> str:
    """Apply NFKC unicode normalization."""
    return unicodedata.normalize("NFKC", text)


def strip_html(text: str) -> str:
    """Remove HTML tags using BeautifulSoup."""
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace: collapse multiple spaces, strip lines."""
    lines = text.splitlines()
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]
    text = "\n".join(lines)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def remove_control_characters(text: str) -> str:
    """Remove non-printable control characters except newlines and tabs."""
    return "".join(
        ch for ch in text
        if unicodedata.category(ch) != "Cc" or ch in ("\n", "\t", "\r")
    )


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def remove_emails(text: str) -> str:
    """Remove email addresses from text."""
    return re.sub(r"\S+@\S+\.\S+", "", text)


def detect_language(text: str) -> tuple[str, float]:
    """Detect language, returning (language_code, confidence)."""
    try:
        lang = detect(text)
        return lang, 0.9  # langdetect doesn't expose confidence directly
    except LangDetectException:
        return "unknown", 0.0


class TextCleaner:
    """Composable text cleaning pipeline."""

    def __init__(
        self,
        do_normalize_unicode: bool = True,
        do_strip_html: bool = True,
        do_normalize_whitespace: bool = True,
        do_remove_control_chars: bool = True,
        do_remove_urls: bool = False,
        do_remove_emails: bool = False,
        min_length: int = 10,
        target_languages: list[str] | None = None,
    ) -> None:
        self.steps: list[tuple[str, callable]] = []
        if do_remove_control_chars:
            self.steps.append(("remove_control_chars", remove_control_characters))
        if do_normalize_unicode:
            self.steps.append(("normalize_unicode", normalize_unicode))
        if do_strip_html:
            self.steps.append(("strip_html", strip_html))
        if do_remove_urls:
            self.steps.append(("remove_urls", remove_urls))
        if do_remove_emails:
            self.steps.append(("remove_emails", remove_emails))
        if do_normalize_whitespace:
            self.steps.append(("normalize_whitespace", normalize_whitespace))
        self.min_length = min_length
        self.target_languages = target_languages

    def clean(self, text: str) -> str | None:
        """Run all cleaning steps on text. Returns None if text is filtered out."""
        for step_name, step_fn in self.steps:
            text = step_fn(text)

        if len(text) < self.min_length:
            return None

        if self.target_languages:
            lang, _ = detect_language(text)
            if lang not in self.target_languages:
                return None

        return text

    def clean_batch(self, texts: list[str]) -> list[str]:
        """Clean a batch of texts, filtering out None results."""
        results = []
        for text in texts:
            cleaned = self.clean(text)
            if cleaned is not None:
                results.append(cleaned)
        logger.info("batch_cleaned", input_count=len(texts), output_count=len(results))
        return results
