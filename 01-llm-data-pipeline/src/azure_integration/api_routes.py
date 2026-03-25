"""Azure Text Analytics API routes for the data pipeline."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/azure-nlp", tags=["azure-nlp"])

_text_client = None


def _get_client():
    global _text_client
    if _text_client is not None:
        return _text_client

    import os
    endpoint = os.getenv("AZURE_TEXT_ANALYTICS_ENDPOINT")
    api_key = os.getenv("AZURE_TEXT_ANALYTICS_KEY")

    if not endpoint or not api_key:
        raise HTTPException(status_code=503, detail="Azure Text Analytics not configured")

    from src.azure_integration.text_analytics import AzureTextAnalytics
    _text_client = AzureTextAnalytics(endpoint=endpoint, api_key=api_key)
    return _text_client


class AnalyzeRequest(BaseModel):
    documents: list[str]
    language: str = "en"


class BatchAnalyzeRequest(BaseModel):
    documents: list[str]
    language: str = "en"
    analyses: list[str] = Field(
        default=["sentiment", "entities", "key_phrases"],
        description="Which analyses to run",
    )


@router.post("/sentiment")
def analyze_sentiment(req: AnalyzeRequest):
    client = _get_client()
    return client.analyze_sentiment(req.documents, req.language)


@router.post("/entities")
def extract_entities(req: AnalyzeRequest):
    client = _get_client()
    return client.extract_entities(req.documents, req.language)


@router.post("/key-phrases")
def extract_key_phrases(req: AnalyzeRequest):
    client = _get_client()
    return client.extract_key_phrases(req.documents, req.language)


@router.post("/detect-language")
def detect_language(req: AnalyzeRequest):
    client = _get_client()
    return client.detect_language(req.documents)


@router.post("/pii")
def detect_pii(req: AnalyzeRequest):
    client = _get_client()
    return client.extract_pii(req.documents, req.language)


@router.post("/analyze")
def full_analysis(req: BatchAnalyzeRequest):
    """Run multiple analyses in one call."""
    client = _get_client()
    return client.analyze_batch(req.documents, req.language)


# ── Azure Blob Storage Routes ──────────────────────────────────────

_blob_store = None


def _get_blob_store():
    global _blob_store
    if _blob_store is not None:
        return _blob_store

    import os
    url = os.getenv("AZURE_STORAGE_URL")
    key = os.getenv("AZURE_STORAGE_KEY")
    container = os.getenv("AZURE_STORAGE_CONTAINER", "llm-pipeline-data")

    if not url:
        raise HTTPException(status_code=503, detail="Azure Blob Storage not configured")

    from azure.storage.blob import BlobServiceClient
    from src.azure_integration.blob_adapter import AzureBlobDataStore

    _blob_store = AzureBlobDataStore(
        storage_account_url=url,
        container_name=container,
        credential=key,
    )
    return _blob_store


class UploadDatasetRequest(BaseModel):
    dataset_name: str
    version: str = "1"
    data: list[dict]


@router.post("/blob/upload-dataset")
def upload_dataset(req: UploadDatasetRequest):
    store = _get_blob_store()
    blob_name = store.upload_dataset(req.data, req.dataset_name, req.version)
    return {"blob_name": blob_name, "rows": len(req.data)}


@router.get("/blob/datasets")
def list_datasets():
    store = _get_blob_store()
    return store.list_datasets()


@router.get("/blob/download-dataset/{dataset_name}/{version}")
def download_dataset(dataset_name: str, version: str = "1"):
    store = _get_blob_store()
    rows = store.download_dataset(dataset_name, version)
    return {"dataset_name": dataset_name, "version": version, "rows": rows}
