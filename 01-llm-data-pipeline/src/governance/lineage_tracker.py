"""Data lineage tracking for transformation history."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class LineageNode:
    """A node in the lineage graph."""

    node_id: str
    data_id: str
    operation: str
    params: dict[str, Any] = field(default_factory=dict)
    parent_ids: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


class LineageTracker:
    """Track data transformations for governance and reproducibility."""

    def __init__(self) -> None:
        self._nodes: dict[str, LineageNode] = {}
        self._data_to_nodes: dict[str, list[str]] = {}

    def record_transformation(
        self,
        input_ids: list[str],
        output_id: str,
        operation: str,
        params: dict[str, Any] | None = None,
    ) -> str:
        """Record a data transformation step."""
        node_id = uuid4().hex[:12]
        node = LineageNode(
            node_id=node_id,
            data_id=output_id,
            operation=operation,
            params=params or {},
            parent_ids=input_ids,
        )
        self._nodes[node_id] = node
        self._data_to_nodes.setdefault(output_id, []).append(node_id)
        logger.info("lineage_recorded", node_id=node_id, operation=operation, output=output_id)
        return node_id

    def get_lineage(self, data_id: str) -> list[LineageNode]:
        """Get full lineage chain for a data point (newest first)."""
        visited: set[str] = set()
        chain: list[LineageNode] = []

        def _traverse(did: str) -> None:
            node_ids = self._data_to_nodes.get(did, [])
            for nid in node_ids:
                if nid in visited:
                    continue
                visited.add(nid)
                node = self._nodes[nid]
                chain.append(node)
                for parent_id in node.parent_ids:
                    _traverse(parent_id)

        _traverse(data_id)
        return chain

    def get_graph(self, data_id: str) -> dict[str, Any]:
        """Get lineage as a graph structure for visualization."""
        lineage = self.get_lineage(data_id)
        nodes = [
            {"id": n.node_id, "data_id": n.data_id, "operation": n.operation, "timestamp": n.timestamp.isoformat()}
            for n in lineage
        ]
        edges = []
        for n in lineage:
            for parent in n.parent_ids:
                parent_nodes = self._data_to_nodes.get(parent, [])
                for pn in parent_nodes:
                    edges.append({"from": pn, "to": n.node_id})
        return {"nodes": nodes, "edges": edges}

    def get_all_operations(self) -> list[str]:
        """Get all unique operations recorded."""
        return list({n.operation for n in self._nodes.values()})
