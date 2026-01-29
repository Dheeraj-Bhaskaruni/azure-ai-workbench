"""Document upload, listing, and deletion endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import DocumentDeleteResponse, DocumentListResponse, DocumentResponse
from src.config.logging_config import get_logger
from src.ingestion.chunker import get_chunker
from src.ingestion.loader import DocumentLoader

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    collection: str = Form("products"),
    tags: str = Form(""),
    chunking_strategy: str = Form("recursive"),
    chunk_size: int = Form(512),
    chunk_overlap: int = Form(64),
    container: ServiceContainer = Depends(get_container),
) -> DocumentResponse:
    """Upload and ingest a document into the vector store."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    # Save upload to temp file
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Load document
        loader = DocumentLoader()
        doc = loader.load(tmp_path)
        doc.metadata.source = file.filename
        if tags:
            doc.metadata.tags = [t.strip() for t in tags.split(",") if t.strip()]

        # Chunk
        chunker = get_chunker(chunking_strategy, chunk_size, chunk_overlap)
        chunks = chunker.chunk(doc.content, doc.id, source=file.filename)

        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks were generated from the document.")

        # Embed
        texts = [c.content for c in chunks]
        emb_result = container.embedding_service.embed_batch(texts, show_progress=False)

        # Ensure collection exists
        try:
            container.vector_store.create_collection(
                collection,
                dimension=container.embedding_service.dimension,
            )
        except Exception:
            pass  # Collection may already exist

        # Store in vector store
        ids = [c.id for c in chunks]
        metadatas = [
            {
                "document_id": doc.id,
                "source": file.filename,
                "chunk_index": c.metadata.chunk_index,
                "section_title": c.metadata.section_title or "",
            }
            for c in chunks
        ]

        container.vector_store.add(
            collection=collection,
            ids=ids,
            embeddings=emb_result.embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(
            "document_uploaded",
            doc_id=doc.id,
            filename=file.filename,
            chunks=len(chunks),
            collection=collection,
        )

        return DocumentResponse(
            id=doc.id,
            source=file.filename,
            title=doc.metadata.title,
            document_type=doc.metadata.document_type.value if doc.metadata.document_type else None,
            chunk_count=len(chunks),
            metadata={"tags": doc.metadata.tags, "collection": collection},
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    collection: str = "products",
    container: ServiceContainer = Depends(get_container),
) -> DocumentListResponse:
    """List all documents in a collection."""
    try:
        count = container.vector_store.count(collection)
    except Exception:
        count = 0

    return DocumentListResponse(
        documents=[],
        total=count,
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: str,
    collection: str = "products",
    container: ServiceContainer = Depends(get_container),
) -> DocumentDeleteResponse:
    """Delete a document and all its chunks from the vector store."""
    # Search for chunks belonging to this document
    try:
        # We need to find all chunk IDs for this document
        # Since vector stores may not support metadata-only queries,
        # we attempt deletion by document_id filter
        embedding = container.embedding_service.embed_text("placeholder")
        results = container.vector_store.search(
            collection=collection,
            query_embedding=embedding,
            top_k=1000,
            filter_metadata={"document_id": document_id},
        )
        chunk_ids = [r.id for r in results]

        if chunk_ids:
            container.vector_store.delete(collection=collection, ids=chunk_ids)

        logger.info("document_deleted", document_id=document_id, chunks=len(chunk_ids))
        return DocumentDeleteResponse(deleted_ids=[document_id], deleted_chunks=len(chunk_ids))
    except Exception as e:
        logger.exception("delete_failed", document_id=document_id)
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")
