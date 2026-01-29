"""Collection management CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import (
    CollectionCreateRequest,
    CollectionListResponse,
    CollectionResponse,
)
from src.config.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("", response_model=CollectionResponse, status_code=201)
async def create_collection(
    request: CollectionCreateRequest,
    container: ServiceContainer = Depends(get_container),
) -> CollectionResponse:
    """Create a new vector store collection."""
    try:
        container.vector_store.create_collection(
            name=request.name,
            dimension=request.dimension,
            distance_fn=request.distance_fn,
        )
        logger.info("collection_created_via_api", name=request.name)
        return CollectionResponse(name=request.name, document_count=0)
    except Exception as e:
        logger.exception("collection_create_failed", name=request.name)
        raise HTTPException(status_code=500, detail=f"Failed to create collection: {str(e)}")


@router.get("", response_model=CollectionListResponse)
async def list_collections(
    container: ServiceContainer = Depends(get_container),
) -> CollectionListResponse:
    """List all available collections."""
    try:
        names = container.vector_store.list_collections()
        collections = []
        for name in names:
            try:
                count = container.vector_store.count(name)
            except Exception:
                count = 0
            collections.append(CollectionResponse(name=name, document_count=count))
        return CollectionListResponse(collections=collections)
    except Exception as e:
        logger.exception("collection_list_failed")
        raise HTTPException(status_code=500, detail=f"Failed to list collections: {str(e)}")


@router.get("/{name}", response_model=CollectionResponse)
async def get_collection(
    name: str,
    container: ServiceContainer = Depends(get_container),
) -> CollectionResponse:
    """Get details of a specific collection."""
    try:
        count = container.vector_store.count(name)
        return CollectionResponse(name=name, document_count=count)
    except Exception as e:
        logger.exception("collection_get_failed", name=name)
        raise HTTPException(status_code=404, detail=f"Collection not found: {name}")


@router.delete("/{name}", status_code=204)
async def delete_collection(
    name: str,
    container: ServiceContainer = Depends(get_container),
) -> None:
    """Delete a collection and all its data."""
    try:
        container.vector_store.delete_collection(name)
        logger.info("collection_deleted_via_api", name=name)
    except Exception as e:
        logger.exception("collection_delete_failed", name=name)
        raise HTTPException(status_code=500, detail=f"Failed to delete collection: {str(e)}")
