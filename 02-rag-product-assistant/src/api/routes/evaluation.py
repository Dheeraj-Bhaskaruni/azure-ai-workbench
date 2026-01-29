"""Evaluation trigger and results endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import EvalResultResponse, EvalTriggerRequest
from src.config.logging_config import get_logger
from src.evaluation.datasets import EvalDataset
from src.evaluation.evaluator import RAGEvaluator

logger = get_logger(__name__)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.post("", response_model=EvalResultResponse)
async def trigger_evaluation(
    request: EvalTriggerRequest,
    container: ServiceContainer = Depends(get_container),
) -> EvalResultResponse:
    """Run a RAG evaluation against a JSONL dataset.

    Retrieves results for each query in the dataset and computes metrics.
    """
    try:
        dataset = EvalDataset.from_jsonl(request.dataset_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {request.dataset_path}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load dataset: {str(e)}")

    if len(dataset) == 0:
        raise HTTPException(status_code=400, detail="Dataset is empty.")

    # Run retrieval for each query
    retriever = container.retriever
    retrieved_map: dict[str, list[str]] = {}

    for entry in dataset.entries:
        try:
            results = retriever.retrieve(
                query=entry.query,
                top_k=request.top_k,
            )
            retrieved_map[entry.query] = [r.id for r in results]
        except Exception:
            logger.exception("eval_retrieval_failed", query=entry.query)
            retrieved_map[entry.query] = []

    # Convert to eval samples
    samples = dataset.to_eval_samples(retrieved_map)

    # Optionally add generated answers
    chain = container.rag_chain
    for sample in samples:
        try:
            rag_result = chain.run(query=sample.query)
            sample.generated_answer = rag_result.answer
            sample.context = "\n".join(s.content for s in rag_result.sources)
        except Exception:
            logger.exception("eval_generation_failed", query=sample.query)

    # Compute metrics
    evaluator = RAGEvaluator()
    metrics = evaluator.evaluate(samples)

    logger.info(
        "evaluation_complete",
        samples=metrics.num_samples,
        mrr=metrics.mrr,
        faithfulness=metrics.faithfulness,
    )

    return EvalResultResponse(
        recall_at_k={str(k): v for k, v in metrics.recall_at_k.items()},
        mrr=metrics.mrr,
        ndcg_at_k={str(k): v for k, v in metrics.ndcg_at_k.items()},
        faithfulness=metrics.faithfulness,
        num_samples=metrics.num_samples,
    )
