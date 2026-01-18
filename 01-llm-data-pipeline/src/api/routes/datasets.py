"""Dataset CRUD API routes."""

from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from src.api.models import DatasetCreate, DatasetListResponse, DatasetResponse, QualityReportResponse
from src.governance.metadata_store import DatasetMetadata, MetadataStore

router = APIRouter()
_store = MetadataStore()


@router.post("/", response_model=DatasetResponse)
async def create_dataset(request: DatasetCreate):
    """Register a new dataset."""
    metadata = DatasetMetadata(
        name=request.name,
        description=request.description,
        source=request.source,
        tags=request.tags,
    )
    _store.register_dataset(metadata)
    return DatasetResponse(
        name=metadata.name,
        version=metadata.version,
        description=metadata.description,
        source=metadata.source,
        row_count=metadata.row_count,
        quality_scores=metadata.quality_scores,
        tags=metadata.tags,
        created_at=metadata.created_at,
    )


@router.get("/", response_model=DatasetListResponse)
async def list_datasets(query: str | None = None, tag: str | None = None):
    """List datasets with optional filtering."""
    tags = [tag] if tag else None
    datasets = _store.search_datasets(query=query, tags=tags)
    items = [
        DatasetResponse(
            name=d.name, version=d.version, description=d.description,
            source=d.source, row_count=d.row_count, quality_scores=d.quality_scores,
            tags=d.tags, created_at=d.created_at,
        )
        for d in datasets
    ]
    return DatasetListResponse(datasets=items, total=len(items))


@router.get("/{name}", response_model=DatasetResponse)
async def get_dataset(name: str, version: str | None = None):
    """Get dataset details."""
    dataset = _store.get_dataset(name, version)
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
    return DatasetResponse(
        name=dataset.name, version=dataset.version, description=dataset.description,
        source=dataset.source, row_count=dataset.row_count, quality_scores=dataset.quality_scores,
        tags=dataset.tags, created_at=dataset.created_at,
    )


@router.delete("/{name}")
async def delete_dataset(name: str, version: str = "1.0.0"):
    """Delete a dataset."""
    if not _store.delete_dataset(name, version):
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
    return {"message": f"Dataset '{name}' v{version} deleted"}


@router.get("/{name}/quality", response_model=QualityReportResponse)
async def get_quality_report(name: str, version: str | None = None):
    """Get quality report for a dataset."""
    dataset = _store.get_dataset(name, version)
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
    return QualityReportResponse(
        dataset_name=dataset.name,
        quality_scores=dataset.quality_scores,
        statistics=dataset.statistics,
    )
