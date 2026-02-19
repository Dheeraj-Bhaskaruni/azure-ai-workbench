"""
Dataset management API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import DatasetCreate, DatasetResponse
from src.data.dataset_registry import DatasetRegistry

router = APIRouter()

_registry = DatasetRegistry()


@router.post("/", response_model=DatasetResponse, status_code=201)
async def register_dataset(data: DatasetCreate) -> DatasetResponse:
    """Register a new dataset version."""
    try:
        ds = _registry.register(
            name=data.name,
            version=data.version,
            path=data.path,
            format=data.format,
            description=data.description,
            schema=data.schema if data.schema else None,
            tags=data.tags if data.tags else None,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return DatasetResponse(
        id=ds.id, name=ds.name, version=ds.version,
        description=ds.description, format=ds.format,
        size_bytes=ds.size_bytes, num_rows=ds.num_rows,
        created_at=ds.created_at,
    )


@router.get("/", response_model=list[str])
async def list_datasets() -> list[str]:
    """List all dataset names."""
    return _registry.list_datasets()


@router.get("/{name}", response_model=list[DatasetResponse])
async def list_versions(name: str) -> list[DatasetResponse]:
    """List all versions of a dataset."""
    versions = _registry.list_versions(name)
    if not versions:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return [
        DatasetResponse(
            id=v.id, name=v.name, version=v.version,
            description=v.description, format=v.format,
            size_bytes=v.size_bytes, num_rows=v.num_rows,
            created_at=v.created_at,
        )
        for v in versions
    ]


@router.get("/{name}/{version}", response_model=DatasetResponse)
async def get_dataset(name: str, version: str) -> DatasetResponse:
    """Get a specific dataset version."""
    ds = _registry.get(name, version)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset version not found")
    return DatasetResponse(
        id=ds.id, name=ds.name, version=ds.version,
        description=ds.description, format=ds.format,
        size_bytes=ds.size_bytes, num_rows=ds.num_rows,
        created_at=ds.created_at,
    )


@router.delete("/{name}/{version}", status_code=204)
async def delete_dataset(name: str, version: str) -> None:
    """Delete a dataset version."""
    if not _registry.delete(name, version):
        raise HTTPException(status_code=404, detail="Dataset version not found")


@router.get("/{name}/compare")
async def compare_versions(name: str, version_a: str, version_b: str) -> dict:
    """Compare two dataset versions."""
    result = _registry.compare_versions(name, version_a, version_b)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result
