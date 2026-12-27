"""Source-grounded fixed device knowledge graph (51 nodes, 81 canonical facts).

Graph inventory:
  - 51 nodes across 7 types:
      generator (1), phase (3), winding (6), insertion_point (24),
      fault_config (6), mechanism (3), measurement (8)
  - 81 directed canonical facts across 6 relation types:
      part-of (3), belongs-to-phase (6), connected-to (20),
      insertion-point-of (24), associated-with-fault (20), observed-by (8)
  - E_fact contains the first 5 relation families (73 facts).
  - E_mp = E_fact U E_fact^{-1} contains 146 directed computational edges across
    10 relation types (5 forward + 5 inverse).
  - The relation-aware scorer reads 70 direct incoming messages at the 24 endpoint
    and six fault-class nodes; observed-by metadata is excluded from E_mp.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from topotemp_fd.constants import (
    ALL_RELATION_TYPES,
    FACT_RELATION_TYPES,
    FAULT_CLASSES,
    FAULT_CONFIG_TO_MECHANISM,
    INSERTION_POINT_IDS,
    INSERTION_POINT_META,
    MEASUREMENT_TARGETS,
    MECHANISMS,
    MECHANISM_TO_WINDINGS,
    MP_RELATION_TO_IDX,
    NODE_TYPE_TO_IDX,
    PHASES,
    WINDINGS,
    WINDING_TO_IDX,
    canonicalize_pos_pair,
    get_winding_ordered_points,
    is_physically_compatible,
)


@dataclass(frozen=True)
class KGNode:
    """Single entity node in the fixed device knowledge graph."""

    node_id: str
    node_type: str
    turn_pct_norm: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class KGEdge:
    """Directed canonical fact triple (source, relation, target) with provenance."""

    source: str
    relation: str
    target: str
    in_e_fact: bool
    source_evidence: str


@dataclass
class DeviceKnowledgeGraph:
    """Container for the fixed device KG and its tensor-ready index representations."""

    nodes: List[KGNode]
    edges: List[KGEdge]

    def __post_init__(self) -> None:
        self.node_to_idx: Dict[str, int] = {n.node_id: i for i, n in enumerate(self.nodes)}
        self.idx_to_node: List[str] = [n.node_id for n in self.nodes]
        self._validate()

    def _validate(self) -> None:
        if len(self.node_to_idx) != len(self.nodes):
            raise ValueError("Duplicate node identifiers detected in device knowledge graph.")
        for edge in self.edges:
            if edge.source not in self.node_to_idx or edge.target not in self.node_to_idx:
                raise ValueError(f"Edge references unknown node: {edge}")
            if edge.relation not in ALL_RELATION_TYPES:
                raise ValueError(f"Unknown relation type: {edge.relation}")

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def fact_edges(self) -> List[KGEdge]:
        """Return canonical edges in E_fact (73 directed facts)."""
        return [e for e in self.edges if e.in_e_fact]

    @property
    def metadata_edges(self) -> List[KGEdge]:
        """Return metadata-only edges excluded from message passing (8 observed-by facts)."""
        return [e for e in self.edges if not e.in_e_fact]

    def node_type_indices(self) -> np.ndarray:
        """Return integer node-type index array of shape [num_nodes]."""
        return np.array([NODE_TYPE_TO_IDX[n.node_type] for n in self.nodes], dtype=np.int64)

    def node_scalar_attributes(self) -> np.ndarray:
        """Return normalized turn-percentage scalar attribute array of shape [num_nodes, 1]."""
        return np.array([[n.turn_pct_norm] for n in self.nodes], dtype=np.float32)

    def endpoint_attribute_matrix(self) -> np.ndarray:
        """Return 7-D engineering attributes for D01-D24: 6-D winding one-hot + 1-D norm turn %."""
        attrs = np.zeros((len(INSERTION_POINT_IDS), len(WINDINGS) + 1), dtype=np.float32)
        for idx, ep_id in enumerate(INSERTION_POINT_IDS):
            meta = INSERTION_POINT_META[ep_id]
            w_idx = WINDING_TO_IDX[str(meta["winding"])]
            attrs[idx, w_idx] = 1.0
            attrs[idx, -1] = float(meta["turn_pct"]) / 100.0
        return attrs

    def build_mp_edges(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct bidirectional message-passing edge arrays E_mp = E_fact U E_fact^{-1}.

        Returns:
            src_idx: Source node indices of shape [146].
            dst_idx: Target node indices of shape [146].
            rel_idx: Relation type indices in [0, 9] of shape [146].
        """
        src_list: List[int] = []
        dst_list: List[int] = []
        rel_list: List[int] = []

        for edge in self.fact_edges:
            u = self.node_to_idx[edge.source]
            v = self.node_to_idx[edge.target]
            # Forward relation (u -> v)
            src_list.append(u)
            dst_list.append(v)
            rel_list.append(MP_RELATION_TO_IDX[edge.relation])
            # Inverse computational relation (v -> u)
            src_list.append(v)
            dst_list.append(u)
            rel_list.append(MP_RELATION_TO_IDX[f"inv:{edge.relation}"])

        return (
            np.asarray(src_list, dtype=np.int64),
            np.asarray(dst_list, dtype=np.int64),
            np.asarray(rel_list, dtype=np.int64),
        )

    def build_normalized_adjacency(self) -> np.ndarray:
        """Construct symmetric normalized untyped adjacency D^{-1/2}(A+I)D^{-1/2} on E_fact.

        Used by the two-layer collapsed-relation GCN control (Kipf & Welling, 2017).
        """
        n = self.num_nodes
        adj = np.eye(n, dtype=np.float32)
        for edge in self.fact_edges:
            u = self.node_to_idx[edge.source]
            v = self.node_to_idx[edge.target]
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        deg = adj.sum(axis=1)
        inv_sqrt_deg = np.where(deg > 0.0, np.power(deg, -0.5), 0.0).astype(np.float32)
        return ((inv_sqrt_deg[:, None] * adj) * inv_sqrt_deg[None, :]).astype(np.float32)

    def export_json(self, output_dir: str | Path) -> None:
        """Export canonical nodes, directed facts, and winding topology to JSON files."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        nodes_payload = [
            {
                "id": n.node_id,
                "type": n.node_type,
                "turn_pct_norm": n.turn_pct_norm,
                "metadata": n.metadata,
            }
            for n in self.nodes
        ]
        edges_payload = [
            {
                "source": e.source,
                "relation": e.relation,
                "target": e.target,
                "in_e_fact": e.in_e_fact,
                "source_evidence": e.source_evidence,
            }
            for e in self.edges
        ]
        winding_payload = {
            "windings": list(WINDINGS),
            "insertion_points": [
                {
                    "id": ep_id,
                    "winding": INSERTION_POINT_META[ep_id]["winding"],
                    "phase": INSERTION_POINT_META[ep_id]["phase"],
                    "turn_pct": INSERTION_POINT_META[ep_id]["turn_pct"],
                    "turn_pct_norm": round(float(INSERTION_POINT_META[ep_id]["turn_pct"]) / 100.0, 6),
                }
                for ep_id in INSERTION_POINT_IDS
            ],
            "winding_adjacent_order": get_winding_ordered_points(),
        }

        with (out_path / "device_kg_nodes.json").open("w", encoding="utf-8") as f:
            json.dump(nodes_payload, f, indent=2)
        with (out_path / "device_kg_edges.json").open("w", encoding="utf-8") as f:
            json.dump(edges_payload, f, indent=2)
        with (out_path / "winding_topology.json").open("w", encoding="utf-8") as f:
            json.dump(winding_payload, f, indent=2)


def build_device_knowledge_graph() -> DeviceKnowledgeGraph:
    """Construct the canonical 51-node, 81-edge device knowledge graph."""
    nodes: List[KGNode] = []

    # 1. Generator (1 node)
    nodes.append(
        KGNode(
            node_id="GENERATOR",
            node_type="generator",
            metadata={"rating_kva": 2.0, "poles": 4, "rotor_type": "salient_pole"},
        )
    )

    # 2. Stator phases (3 nodes)
    for phase in PHASES:
        nodes.append(KGNode(node_id=phase, node_type="phase"))

    # 3. Physical windings (6 nodes)
    for w in WINDINGS:
        nodes.append(
            KGNode(
                node_id=w["id"],
                node_type="winding",
                metadata={"phase": w["phase"], "terminals": w["terminals"]},
            )
        )

    # 4. Fault insertion points D01-D24 (24 nodes)
    for ep_id in INSERTION_POINT_IDS:
        meta = INSERTION_POINT_META[ep_id]
        turn_pct = float(meta["turn_pct"])
        nodes.append(
            KGNode(
                node_id=ep_id,
                node_type="insertion_point",
                turn_pct_norm=round(turn_pct / 100.0, 6),
                metadata={
                    "winding": meta["winding"],
                    "phase": meta["phase"],
                    "turn_pct": turn_pct,
                },
            )
        )

    # 5. Fault configurations (6 nodes)
    for fc in FAULT_CLASSES:
        nodes.append(KGNode(node_id=fc, node_type="fault_config"))

    # 6. Fault mechanisms (3 nodes)
    for mech in MECHANISMS:
        nodes.append(KGNode(node_id=mech, node_type="mechanism"))

    # 7. Electrical measurement channels (8 nodes)
    for ch_id, target, csv_col in MEASUREMENT_TARGETS:
        nodes.append(
            KGNode(
                node_id=ch_id,
                node_type="measurement",
                metadata={"csv_column": csv_col, "monitored_entity": target},
            )
        )

    edges: List[KGEdge] = []

    # Relation 1: part-of (3 edges)
    for phase in PHASES:
        edges.append(
            KGEdge(
                source=phase,
                relation="part-of",
                target="GENERATOR",
                in_e_fact=True,
                source_evidence="Tominaga et al. (2024), Fig. 11",
            )
        )

    # Relation 2: belongs-to-phase (6 edges)
    for w in WINDINGS:
        edges.append(
            KGEdge(
                source=w["id"],
                relation="belongs-to-phase",
                target=w["phase"],
                in_e_fact=True,
                source_evidence="Tominaga et al. (2024), Figs. 8 and 11",
            )
        )

    # Relation 3: connected-to (20 edges, adjacent insertion points in ascending turn % order)
    ordered_by_winding = get_winding_ordered_points()
    for winding_id, ep_list in ordered_by_winding.items():
        for src_ep, dst_ep in zip(ep_list[:-1], ep_list[1:]):
            edges.append(
                KGEdge(
                    source=src_ep,
                    relation="connected-to",
                    target=dst_ep,
                    in_e_fact=True,
                    source_evidence=f"Tominaga et al. (2024), Fig. 8 ({winding_id})",
                )
            )

    # Relation 4: insertion-point-of (24 edges)
    for ep_id in INSERTION_POINT_IDS:
        winding_id = str(INSERTION_POINT_META[ep_id]["winding"])
        edges.append(
            KGEdge(
                source=ep_id,
                relation="insertion-point-of",
                target=winding_id,
                in_e_fact=True,
                source_evidence="Tominaga et al. (2024), Fig. 8",
            )
        )

    # Relation 5: associated-with-fault (20 edges: 6 config->mechanism + 14 mechanism->winding)
    for fc, mech in FAULT_CONFIG_TO_MECHANISM.items():
        edges.append(
            KGEdge(
                source=fc,
                relation="associated-with-fault",
                target=mech,
                in_e_fact=True,
                source_evidence="Tominaga et al. (2024), Fig. 3; Rocha & Monaro (2023); Rocha, Sousa & Monaro (2023)",
            )
        )
    for mech, windings in MECHANISM_TO_WINDINGS.items():
        for w_id in windings:
            edges.append(
                KGEdge(
                    source=mech,
                    relation="associated-with-fault",
                    target=w_id,
                    in_e_fact=True,
                    source_evidence="Tominaga et al. (2024), Figs. 3 and 8; Rocha & Monaro (2023); Rocha, Sousa & Monaro (2023)",
                )
            )

    # Relation 6: observed-by (8 metadata edges, excluded from E_mp)
    for ch_id, target, csv_col in MEASUREMENT_TARGETS:
        edges.append(
            KGEdge(
                source=target,
                relation="observed-by",
                target=ch_id,
                in_e_fact=False,
                source_evidence=f"Tominaga et al. (2024), Figs. 5-6 and Table 5 ({csv_col})",
            )
        )

    kg = DeviceKnowledgeGraph(nodes=nodes, edges=edges)

    # Strict schema assertions matching the specification.
    assert kg.num_nodes == 51, f"Expected 51 nodes, got {kg.num_nodes}"
    assert len(kg.edges) == 81, f"Expected 81 canonical facts, got {len(kg.edges)}"
    assert len(kg.fact_edges) == 73, f"Expected 73 E_fact edges, got {len(kg.fact_edges)}"
    assert len(kg.metadata_edges) == 8, f"Expected 8 observed-by facts, got {len(kg.metadata_edges)}"
    return kg


def build_candidate_sets(
    train_fault_classes: Sequence[str],
    train_pos_pairs: Sequence[Tuple[str, str]],
) -> Dict[str, List[Tuple[str, str]]]:
    """Construct physically verified class-conditioned candidate sets strictly from training data.

    For each fault class c:
      1. Collect all unordered POS pairs observed in the training partition: P_c^{(k)}.
      2. Retain only pairs satisfying the physical compatibility indicator kappa(c, p) = 1.
    """
    if len(train_fault_classes) != len(train_pos_pairs):
        raise ValueError("train_fault_classes and train_pos_pairs must have equal length.")

    raw_by_class: Dict[str, set[Tuple[str, str]]] = {c: set() for c in FAULT_CLASSES}
    for cls_name, pair in zip(train_fault_classes, train_pos_pairs):
        raw_by_class[cls_name].add(canonicalize_pos_pair(pair[0], pair[1]))

    verified: Dict[str, List[Tuple[str, str]]] = {}
    for cls_name in FAULT_CLASSES:
        compatible = sorted(
            p for p in raw_by_class[cls_name] if is_physically_compatible(cls_name, p)
        )
        verified[cls_name] = compatible
    return verified


def summarize_graph_schema(kg: DeviceKnowledgeGraph) -> Dict[str, object]:
    """Return node-type and relation-type count dictionaries for auditing."""
    node_counts: Dict[str, int] = {}
    for n in kg.nodes:
        node_counts[n.node_type] = node_counts.get(n.node_type, 0) + 1

    rel_counts: Dict[str, int] = {}
    for e in kg.edges:
        rel_counts[e.relation] = rel_counts.get(e.relation, 0) + 1

    src, dst, _ = kg.build_mp_edges()
    scoring_node_ids = {
        kg.node_to_idx[node_id] for node_id in INSERTION_POINT_IDS + FAULT_CLASSES
    }
    scoring_message_count = int(sum(int(target) in scoring_node_ids for target in dst))
    if scoring_message_count != 70:
        raise ValueError(
            f"Expected 70 direct incoming messages at scoring nodes, found {scoring_message_count}."
        )
    return {
        "total_nodes": kg.num_nodes,
        "node_counts": node_counts,
        "total_facts": len(kg.edges),
        "e_fact_count": len(kg.fact_edges),
        "e_mp_count": int(len(src)),
        "scoring_node_count": len(scoring_node_ids),
        "scoring_incoming_message_count": scoring_message_count,
        "metadata_count": len(kg.metadata_edges),
        "relation_counts": rel_counts,
        "fact_relations": list(FACT_RELATION_TYPES),
    }
