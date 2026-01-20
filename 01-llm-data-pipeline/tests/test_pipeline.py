"""Integration test for the processing pipeline."""

from src.ingestion.base import Document
from src.processing.pipeline import ProcessingPipeline


def test_pipeline_with_custom_steps(sample_documents):
    pipeline = ProcessingPipeline()

    def upper_step(docs, **kwargs):
        for doc in docs:
            doc.content = doc.content.upper()
        return docs

    def filter_step(docs, **kwargs):
        return [d for d in docs if len(d.content) > 20]

    pipeline.add_step("uppercase", upper_step)
    pipeline.add_step("filter", filter_step)

    result_docs, result = pipeline.process(sample_documents)
    assert result.input_count == 3
    assert result.output_count <= 3
    assert all(d.content == d.content.upper() for d in result_docs)


def test_pipeline_disabled_step():
    pipeline = ProcessingPipeline()

    def noop(docs, **kwargs):
        return docs

    def drop_all(docs, **kwargs):
        return []

    pipeline.add_step("noop", noop)
    pipeline.add_step("drop", drop_all, enabled=False)

    docs = [Document(content="test", source="test", doc_id="1")]
    result_docs, result = pipeline.process(docs)
    assert result.output_count == 1  # drop step was disabled


def test_pipeline_empty_input():
    pipeline = ProcessingPipeline()
    result_docs, result = pipeline.process([])
    assert result.input_count == 0
    assert result.output_count == 0
