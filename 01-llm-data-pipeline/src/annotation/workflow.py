"""Annotation workflow manager for task creation, assignment, and review."""

from collections import defaultdict
from datetime import datetime

from src.annotation.schema import (
    AnnotationResult,
    AnnotationTask,
    Annotator,
    AnnotationLabel,
    TaskStatus,
)
from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AnnotationWorkflow:
    """Manage annotation task lifecycle."""

    def __init__(self, min_annotations_per_task: int = 2) -> None:
        self.tasks: dict[str, AnnotationTask] = {}
        self.annotators: dict[str, Annotator] = {}
        self.min_annotations = min_annotations_per_task
        self._assignment_counts: dict[str, int] = defaultdict(int)

    def register_annotator(self, annotator: Annotator) -> None:
        self.annotators[annotator.id] = annotator
        logger.info("annotator_registered", id=annotator.id, name=annotator.name)

    def create_tasks(
        self,
        texts: list[str],
        instruction: str,
        label_schema: list[AnnotationLabel],
        metadata_list: list[dict] | None = None,
    ) -> list[AnnotationTask]:
        """Create annotation tasks from a list of texts."""
        tasks = []
        for i, text in enumerate(texts):
            meta = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
            task = AnnotationTask(
                text=text,
                instruction=instruction,
                label_schema=label_schema,
                metadata=meta,
            )
            self.tasks[task.id] = task
            tasks.append(task)
        logger.info("tasks_created", count=len(tasks))
        return tasks

    def assign_tasks(self, strategy: str = "round_robin") -> dict[str, list[str]]:
        """Assign pending tasks to annotators. Returns {annotator_id: [task_ids]}."""
        pending = [t for t in self.tasks.values() if t.status == TaskStatus.PENDING]
        annotator_ids = list(self.annotators.keys())
        if not annotator_ids:
            logger.warning("no_annotators_available")
            return {}

        assignments: dict[str, list[str]] = defaultdict(list)

        if strategy == "round_robin":
            for i, task in enumerate(pending):
                annotator_id = annotator_ids[i % len(annotator_ids)]
                task.assignee = annotator_id
                task.status = TaskStatus.ASSIGNED
                task.updated_at = datetime.utcnow()
                assignments[annotator_id].append(task.id)
                self._assignment_counts[annotator_id] += 1

        elif strategy == "expertise":
            for task in pending:
                best = min(annotator_ids, key=lambda a: self._assignment_counts[a])
                task.assignee = best
                task.status = TaskStatus.ASSIGNED
                task.updated_at = datetime.utcnow()
                assignments[best].append(task.id)
                self._assignment_counts[best] += 1

        logger.info("tasks_assigned", total=len(pending), strategy=strategy)
        return dict(assignments)

    def submit_annotation(self, task_id: str, result: AnnotationResult) -> bool:
        """Submit an annotation result for a task."""
        task = self.tasks.get(task_id)
        if not task:
            logger.error("task_not_found", task_id=task_id)
            return False
        task.results.append(result)
        task.updated_at = datetime.utcnow()
        if len(task.results) >= self.min_annotations:
            task.status = TaskStatus.REVIEW
        else:
            task.status = TaskStatus.IN_PROGRESS
        logger.info("annotation_submitted", task_id=task_id, total_annotations=len(task.results))
        return True

    def review_annotation(self, task_id: str, approved: bool, reviewer_notes: str = "") -> None:
        """Review and approve/reject a completed annotation task."""
        task = self.tasks.get(task_id)
        if not task:
            return
        if approved:
            task.status = TaskStatus.COMPLETED
        else:
            task.status = TaskStatus.REJECTED
            task.metadata["reviewer_notes"] = reviewer_notes
        task.updated_at = datetime.utcnow()
        logger.info("annotation_reviewed", task_id=task_id, approved=approved)

    def get_progress(self) -> dict[str, int]:
        """Get task progress summary."""
        counts: dict[str, int] = defaultdict(int)
        for task in self.tasks.values():
            counts[task.status.value] += 1
        counts["total"] = len(self.tasks)
        return dict(counts)

    def get_annotator_tasks(self, annotator_id: str) -> list[AnnotationTask]:
        """Get all tasks assigned to an annotator."""
        return [t for t in self.tasks.values() if t.assignee == annotator_id]
