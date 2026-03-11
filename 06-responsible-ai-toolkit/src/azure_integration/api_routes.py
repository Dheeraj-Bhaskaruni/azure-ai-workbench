"""Azure API routes for the Responsible AI Toolkit."""

from __future__ import annotations

import os
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/azure", tags=["azure"])


# ── Lazy clients ─────────────────────────────────────────────────

_content_safety = None
_pii_client = None
_rai_dashboard = None


def _get_content_safety():
    global _content_safety
    if _content_safety is not None:
        return _content_safety

    endpoint = os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT")
    if not endpoint:
        raise HTTPException(status_code=503, detail="Azure Content Safety not configured")

    from src.azure_integration.content_safety import AzureContentSafety
    _content_safety = AzureContentSafety()
    return _content_safety


def _get_pii_client():
    global _pii_client
    if _pii_client is not None:
        return _pii_client

    endpoint = os.getenv("AZURE_TEXT_ANALYTICS_ENDPOINT")
    if not endpoint:
        raise HTTPException(status_code=503, detail="Azure Text Analytics not configured")

    from src.azure_integration.text_analytics import AzureTextAnalyticsPII
    _pii_client = AzureTextAnalyticsPII()
    return _pii_client


def _get_rai_dashboard():
    global _rai_dashboard
    if _rai_dashboard is not None:
        return _rai_dashboard

    sub = os.getenv("AZURE_ML_SUBSCRIPTION_ID")
    if not sub:
        raise HTTPException(status_code=503, detail="Azure ML not configured")

    from src.azure_integration.responsible_ai_dashboard import AzureResponsibleAIDashboard
    _rai_dashboard = AzureResponsibleAIDashboard()
    return _rai_dashboard


# ── Request Models ───────────────────────────────────────────────

class TextsRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    language: str = "en"


class ContentSafetyRequest(BaseModel):
    text: str


class MemorizationScanRequest(BaseModel):
    model_outputs: list[str]
    training_samples: list[str]
    language: str = "en"


# ── Content Safety Routes ────────────────────────────────────────

@router.post("/content-safety/analyze")
def analyze_content_safety(req: ContentSafetyRequest):
    """Analyze text for harmful content using Azure Content Safety."""
    client = _get_content_safety()
    return client.analyze_text(req.text)


@router.post("/content-safety/batch")
def batch_content_safety(req: TextsRequest):
    """Batch analyze texts for harmful content."""
    client = _get_content_safety()
    return client.analyze_batch(req.texts)


# ── PII Detection Routes ────────────────────────────────────────

@router.post("/pii/detect")
def detect_pii(req: TextsRequest):
    """Detect PII in texts using Azure Text Analytics."""
    client = _get_pii_client()
    return client.detect_pii(req.texts, req.language)


@router.post("/pii/memorization-scan")
def scan_memorization(req: MemorizationScanRequest):
    """Scan model outputs for potential training data memorization."""
    client = _get_pii_client()
    return client.scan_for_memorization(
        model_outputs=req.model_outputs,
        training_data_samples=req.training_samples,
        language=req.language,
    )


@router.post("/pii/bias-analysis")
def analyze_bias(req: TextsRequest):
    """Detect demographic mentions that may indicate bias."""
    client = _get_pii_client()
    return client.analyze_bias_in_text(req.texts, req.language)


# ── Responsible AI Dashboard Routes ──────────────────────────────

@router.get("/rai/insights")
def list_rai_insights():
    """List existing RAI insight runs."""
    dashboard = _get_rai_dashboard()
    return dashboard.list_rai_insights()


# ── Status ───────────────────────────────────────────────────────

@router.get("/status")
def azure_status():
    """Check Azure service connectivity."""
    status = {"services": {}}

    # Check Content Safety
    try:
        _get_content_safety()
        status["services"]["content_safety"] = "configured"
    except Exception:
        status["services"]["content_safety"] = "not configured"

    # Check Text Analytics
    try:
        _get_pii_client()
        status["services"]["text_analytics"] = "configured"
    except Exception:
        status["services"]["text_analytics"] = "not configured"

    # Check Azure ML
    try:
        dashboard = _get_rai_dashboard()
        info = dashboard.verify_connection()
        status["services"]["azure_ml"] = info["status"]
        status["workspace"] = info.get("workspace")
    except Exception:
        status["services"]["azure_ml"] = "not configured"

    status["overall"] = "healthy" if any(
        v == "configured" or v == "connected"
        for v in status["services"].values()
    ) else "disconnected"

    return status
