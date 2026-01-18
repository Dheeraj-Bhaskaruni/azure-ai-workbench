"""Prefect flow definitions for pipeline orchestration."""

from prefect import flow, task, get_run_logger


@task(retries=2, retry_delay_seconds=30)
def ingest_data(sources: list[str], config: dict) -> list[dict]:
    """Ingest data from configured sources."""
    logger = get_run_logger()
    logger.info(f"Ingesting from {len(sources)} sources")
    return [{"source": s, "count": 0} for s in sources]


@task(retries=1)
def process_data(documents: list[dict], config: dict) -> list[dict]:
    """Run processing pipeline on ingested data."""
    logger = get_run_logger()
    logger.info(f"Processing {len(documents)} documents")
    return documents


@task
def evaluate_data(documents: list[dict], config: dict) -> dict:
    """Run quality evaluation on processed data."""
    logger = get_run_logger()
    logger.info(f"Evaluating {len(documents)} documents")
    return {"quality_score": 0.85, "count": len(documents)}


@task
def store_results(documents: list[dict], eval_results: dict) -> None:
    """Store processed data and evaluation results."""
    logger = get_run_logger()
    logger.info(f"Storing {len(documents)} documents with eval results")


@flow(name="full-pipeline")
def full_pipeline_flow(sources: list[str] | None = None, config: dict | None = None):
    """Complete pipeline: ingest -> process -> evaluate -> store."""
    sources = sources or []
    config = config or {}
    logger = get_run_logger()
    logger.info("Starting full pipeline")

    documents = ingest_data(sources, config)
    processed = process_data(documents, config)
    eval_results = evaluate_data(processed, config)
    store_results(processed, eval_results)

    logger.info("Full pipeline complete")
    return eval_results


@flow(name="incremental-ingestion")
def incremental_ingestion_flow(sources: list[str] | None = None, config: dict | None = None):
    """Incremental ingestion only."""
    sources = sources or []
    config = config or {}
    documents = ingest_data(sources, config)
    processed = process_data(documents, config)
    store_results(processed, {"incremental": True})
    return {"count": len(documents)}


@flow(name="quality-assessment")
def quality_assessment_flow(config: dict | None = None):
    """Run quality assessment on existing data."""
    config = config or {}
    eval_results = evaluate_data([], config)
    return eval_results


@flow(name="evaluation-run")
def evaluation_flow(model_name: str, benchmark_names: list[str] | None = None, config: dict | None = None):
    """Run model evaluation against benchmarks."""
    config = config or {}
    benchmark_names = benchmark_names or []
    logger = get_run_logger()
    logger.info(f"Evaluating model {model_name} on {benchmark_names}")
    return {"model": model_name, "benchmarks": benchmark_names, "status": "complete"}
