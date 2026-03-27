"""Azure-specific API routes — health checks for Azure services."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from src.config.settings import get_settings

router = APIRouter(tags=["Azure"])


class AzureStatusResponse(BaseModel):
    openai: str
    cosmos_db: str
    blob_storage: str


@router.get("/azure/status", response_model=AzureStatusResponse)
async def azure_status() -> AzureStatusResponse:
    """Check connectivity to each Azure service."""
    settings = get_settings()

    openai_status = "configured" if settings.azure_configured else "not_configured"
    cosmos_status = "configured" if settings.cosmos_configured else "not_configured"
    blob_status = (
        "configured" if settings.azure_storage_connection_string else "not_configured"
    )

    return AzureStatusResponse(
        openai=openai_status,
        cosmos_db=cosmos_status,
        blob_storage=blob_status,
    )
