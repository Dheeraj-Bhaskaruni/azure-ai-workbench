"""End-to-end Azure Text Analytics demo for the LLM Data Pipeline.

Demonstrates:
1. Sentiment analysis on sample documents
2. Named entity extraction
3. Key phrase extraction
4. Language detection
5. PII detection and redaction
6. Full batch analysis pipeline
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}\n")


SAMPLE_DOCUMENTS = [
    "Azure Machine Learning is a cloud service that helps data scientists build, train, and deploy machine learning models. It provides a comprehensive set of tools including automated ML, designer, and notebooks.",
    "The customer reported terrible performance with our API. Response times exceeded 5 seconds and several requests returned 500 errors. The support team needs to investigate immediately.",
    "John Smith from Microsoft called at 555-123-4567 regarding the contract renewal. His email is john.smith@microsoft.com and his SSN is 123-45-6789.",
    "Les modèles d'apprentissage automatique transforment l'industrie. Les entreprises utilisent l'IA pour améliorer leurs processus de décision et automatiser les tâches répétitives.",
    "Our Q1 revenue was $2.3 million, up 15% from last quarter. The machine learning team at Auburn University developed a new recommendation engine that improved click-through rates by 23%.",
]


def main():
    from dotenv import load_dotenv
    load_dotenv()

    endpoint = os.getenv("AZURE_TEXT_ANALYTICS_ENDPOINT")
    api_key = os.getenv("AZURE_TEXT_ANALYTICS_KEY")

    if not endpoint or not api_key:
        print("ERROR: Set AZURE_TEXT_ANALYTICS_ENDPOINT and AZURE_TEXT_ANALYTICS_KEY")
        sys.exit(1)

    from src.azure_integration.text_analytics import AzureTextAnalytics

    client = AzureTextAnalytics(endpoint=endpoint, api_key=api_key)

    # ── Step 1: Language Detection ───────────────────────────────
    banner("Step 1: Language Detection")
    languages = client.detect_language(SAMPLE_DOCUMENTS)
    for lang in languages:
        if "error" in lang:
            print(f"  Doc {lang['id']}: ERROR - {lang['error']}")
        else:
            print(f"  Doc {lang['id']}: {lang['language']} ({lang['iso_code']}) confidence={lang['confidence']:.2f}")

    # ── Step 2: Sentiment Analysis ───────────────────────────────
    banner("Step 2: Sentiment Analysis")
    sentiments = client.analyze_sentiment(SAMPLE_DOCUMENTS[:3])  # English docs only
    for s in sentiments:
        if "error" in s:
            print(f"  Doc {s['id']}: ERROR")
            continue
        scores = s["confidence"]
        print(f"  Doc {s['id']}: {s['sentiment'].upper()}")
        print(f"    positive={scores['positive']:.2f}  neutral={scores['neutral']:.2f}  negative={scores['negative']:.2f}")
        if s.get("sentences"):
            for sent in s["sentences"][:2]:
                print(f"    └─ \"{sent['text'][:60]}...\" → {sent['sentiment']}")

    # ── Step 3: Named Entity Extraction ──────────────────────────
    banner("Step 3: Named Entity Extraction")
    entities = client.extract_entities(SAMPLE_DOCUMENTS[:3])
    for ent in entities:
        if "error" in ent:
            continue
        print(f"  Doc {ent['id']}:")
        for e in ent["entities"][:8]:
            print(f"    [{e['category']}] \"{e['text']}\" (confidence={e['confidence']:.2f})")

    # ── Step 4: Key Phrase Extraction ────────────────────────────
    banner("Step 4: Key Phrase Extraction")
    phrases = client.extract_key_phrases(SAMPLE_DOCUMENTS[:3])
    for p in phrases:
        if "error" in p:
            continue
        print(f"  Doc {p['id']}: {', '.join(p['key_phrases'][:6])}")

    # ── Step 5: PII Detection & Redaction ────────────────────────
    banner("Step 5: PII Detection & Redaction")
    pii_doc = [SAMPLE_DOCUMENTS[2]]  # The one with PII
    pii_results = client.extract_pii(pii_doc)
    for p in pii_results:
        if "error" in p:
            continue
        print(f"  Original: {pii_doc[0][:80]}...")
        print(f"  Redacted: {p['redacted_text'][:80]}...")
        print(f"  PII found:")
        for e in p["entities"]:
            print(f"    [{e['category']}] \"{e['text']}\" confidence={e['confidence']:.2f}")

    # ── Step 6: Full Batch Analysis ──────────────────────────────
    banner("Step 6: Full Batch Analysis")
    batch_results = client.analyze_batch(SAMPLE_DOCUMENTS[:3])
    for i, result in enumerate(batch_results):
        print(f"\n  Document {i}:")
        print(f"    Preview: \"{result['text_preview']}\"")
        if result.get("sentiment") and "error" not in result["sentiment"]:
            print(f"    Sentiment: {result['sentiment']['sentiment']}")
        if result.get("entities") and "error" not in result["entities"]:
            count = len(result["entities"]["entities"])
            print(f"    Entities: {count} found")
        if result.get("key_phrases") and "error" not in result["key_phrases"]:
            kps = result["key_phrases"]["key_phrases"][:3]
            print(f"    Key Phrases: {', '.join(kps)}")

    # ── Summary ──────────────────────────────────────────────────
    banner("Demo Complete!")
    print("Azure Text Analytics capabilities demonstrated:")
    print("  1. Multi-language detection (English, French)")
    print("  2. Sentiment analysis (positive/negative/neutral)")
    print("  3. Named entity recognition (Person, Organization, etc.)")
    print("  4. Key phrase extraction")
    print("  5. PII detection & automatic redaction")
    print("  6. Full batch analysis pipeline")
    print("\nPipeline integration:")
    print("  - AzureNLPEnrichmentStep: adds sentiment + entities to pipeline docs")
    print("  - AzurePIIRedactionStep: Azure-powered PII redaction")
    print("  - API routes at /api/v1/azure-nlp/*")


if __name__ == "__main__":
    main()
