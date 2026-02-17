"""
Model lineage tracking - traces the full provenance of a model version
from dataset through training to deployment.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class NodeType(str, Enum):
    DATASET = "dataset"
    FEATURE_SET = "feature_set"
    TRANSFORM = "transform"
    TRAINING_RUN = "training_run"
    MODEL = "model"
    EVALUATION = "evaluation"
    DEPLOYMENT = "deployment"


class LineageNode(BaseModel):
    """A node in the lineage graph."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    node_type: NodeType
    name: str
    version: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class LineageEdge(BaseModel):
    """A directed edge in the lineage graph (source -> target)."""
    source_id: str
    target_id: str
    relationship: str = "produced_by"  # produced_by, derived_from, trained_on, evaluated_with
    metadata: dict[str, Any] = Field(default_factory=dict)


class LineageGraph(BaseModel):
    """A complete lineage graph for a model."""
    nodes: dict[str, LineageNode] = Field(default_factory=dict)
    edges: list[LineageEdge] = Field(default_factory=list)

    def add_node(self, node: LineageNode) -> None:
        self.nodes[node.id] = node

    def add_edge(self, source_id: str, target_id: str, relationship: str = "produced_by", **metadata: Any) -> None:
        if source_id not in self.nodes:
            raise ValueError(f"Source node {source_id} not in graph")
        if target_id not in self.nodes:
            raise ValueError(f"Target node {target_id} not in graph")
        edge = LineageEdge(source_id=source_id, target_id=target_id, relationship=relationship, metadata=metadata)
        self.edges.append(edge)

    def get_ancestors(self, node_id: str) -> list[LineageNode]:
        """Get all upstream nodes (ancestors) of a node."""
        visited: set[str] = set()
        ancestors: list[LineageNode] = []

        def _traverse(nid: str) -> None:
            for edge in self.edges:
                if edge.target_id == nid and edge.source_id not in visited:
                    visited.add(edge.source_id)
                    ancestors.append(self.nodes[edge.source_id])
                    _traverse(edge.source_id)

        _traverse(node_id)
        return ancestors

    def get_descendants(self, node_id: str) -> list[LineageNode]:
        """Get all downstream nodes (descendants) of a node."""
        visited: set[str] = set()
        descendants: list[LineageNode] = []

        def _traverse(nid: str) -> None:
            for edge in self.edges:
                if edge.source_id == nid and edge.target_id not in visited:
                    visited.add(edge.target_id)
                    descendants.append(self.nodes[edge.target_id])
                    _traverse(edge.target_id)

        _traverse(node_id)
        return descendants

    def get_direct_parents(self, node_id: str) -> list[LineageNode]:
        return [self.nodes[e.source_id] for e in self.edges if e.target_id == node_id]

    def get_direct_children(self, node_id: str) -> list[LineageNode]:
        return [self.nodes[e.target_id] for e in self.edges if e.source_id == node_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": {nid: n.model_dump() for nid, n in self.nodes.items()},
            "edges": [e.model_dump() for e in self.edges],
        }


class LineageTracker:
    """
    Tracks the full lineage of models across the ML lifecycle.
    """

    def __init__(self) -> None:
        self._graphs: dict[str, LineageGraph] = {}  # model_name:version -> graph

    def _key(self, model_name: str, version: str) -> str:
        return f"{model_name}:{version}"

    def create_lineage(self, model_name: str, version: str) -> LineageGraph:
        key = self._key(model_name, version)
        graph = LineageGraph()
        self._graphs[key] = graph
        logger.info("Created lineage graph", model_name=model_name, version=version)
        return graph

    def get_lineage(self, model_name: str, version: str) -> Optional[LineageGraph]:
        return self._graphs.get(self._key(model_name, version))

    def record_training(
        self,
        model_name: str,
        model_version: str,
        dataset_name: str,
        dataset_version: str,
        run_id: str,
        feature_names: list[str] | None = None,
        transform_steps: list[str] | None = None,
        training_params: dict[str, Any] | None = None,
    ) -> LineageGraph:
        """Record the full training lineage for a model version."""
        graph = self.create_lineage(model_name, model_version)

        # Dataset node
        dataset_node = LineageNode(
            node_type=NodeType.DATASET,
            name=dataset_name,
            version=dataset_version,
        )
        graph.add_node(dataset_node)
        prev_id = dataset_node.id

        # Feature set node
        if feature_names:
            feature_node = LineageNode(
                node_type=NodeType.FEATURE_SET,
                name=f"{dataset_name}_features",
                metadata={"features": feature_names},
            )
            graph.add_node(feature_node)
            graph.add_edge(dataset_node.id, feature_node.id, relationship="derived_from")
            prev_id = feature_node.id

        # Transform steps
        if transform_steps:
            for step_name in transform_steps:
                transform_node = LineageNode(
                    node_type=NodeType.TRANSFORM,
                    name=step_name,
                )
                graph.add_node(transform_node)
                graph.add_edge(prev_id, transform_node.id, relationship="transformed_by")
                prev_id = transform_node.id

        # Training run node
        run_node = LineageNode(
            node_type=NodeType.TRAINING_RUN,
            name=f"run_{run_id}",
            metadata={"run_id": run_id, "parameters": training_params or {}},
        )
        graph.add_node(run_node)
        graph.add_edge(prev_id, run_node.id, relationship="trained_on")

        # Model node
        model_node = LineageNode(
            node_type=NodeType.MODEL,
            name=model_name,
            version=model_version,
        )
        graph.add_node(model_node)
        graph.add_edge(run_node.id, model_node.id, relationship="produced_by")

        logger.info(
            "Recorded training lineage",
            model_name=model_name,
            version=model_version,
            num_nodes=len(graph.nodes),
        )
        return graph

    def record_evaluation(
        self,
        model_name: str,
        model_version: str,
        eval_dataset: str,
        eval_metrics: dict[str, float],
    ) -> Optional[LineageGraph]:
        """Add an evaluation node to existing lineage."""
        graph = self.get_lineage(model_name, model_version)
        if graph is None:
            return None

        # Find the model node
        model_nodes = [n for n in graph.nodes.values() if n.node_type == NodeType.MODEL and n.name == model_name]
        if not model_nodes:
            return None

        eval_node = LineageNode(
            node_type=NodeType.EVALUATION,
            name=f"eval_{eval_dataset}",
            metadata={"dataset": eval_dataset, "metrics": eval_metrics},
        )
        graph.add_node(eval_node)
        graph.add_edge(model_nodes[0].id, eval_node.id, relationship="evaluated_with")
        return graph

    def record_deployment(
        self,
        model_name: str,
        model_version: str,
        environment: str,
        deployment_metadata: dict[str, Any] | None = None,
    ) -> Optional[LineageGraph]:
        """Add a deployment node to existing lineage."""
        graph = self.get_lineage(model_name, model_version)
        if graph is None:
            return None

        model_nodes = [n for n in graph.nodes.values() if n.node_type == NodeType.MODEL and n.name == model_name]
        if not model_nodes:
            return None

        deploy_node = LineageNode(
            node_type=NodeType.DEPLOYMENT,
            name=f"deploy_{environment}",
            metadata={"environment": environment, **(deployment_metadata or {})},
        )
        graph.add_node(deploy_node)
        graph.add_edge(model_nodes[0].id, deploy_node.id, relationship="deployed_to")
        return graph

    def get_dataset_impact(self, dataset_name: str) -> list[dict[str, str]]:
        """Find all models that depend on a dataset."""
        impacted: list[dict[str, str]] = []
        for key, graph in self._graphs.items():
            dataset_nodes = [n for n in graph.nodes.values() if n.node_type == NodeType.DATASET and n.name == dataset_name]
            for dn in dataset_nodes:
                descendants = graph.get_descendants(dn.id)
                models = [d for d in descendants if d.node_type == NodeType.MODEL]
                for m in models:
                    impacted.append({"model_name": m.name, "version": m.version, "lineage_key": key})
        return impacted
