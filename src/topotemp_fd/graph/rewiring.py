"""Degree-preserving, endpoint-type-preserving winding topology rewiring control.

Rewires only the two physical winding relation families (`connected-to` and
`insertion-point-of`) via double-edge swaps while preserving:
  - exact node set and node attributes,
  - all other relation families (`part-of`, `belongs-to-phase`, `associated-with-fault`, `observed-by`),
  - exact relation-specific in-degree and out-degree sequences,
  - absence of self-loops, duplicate directed edges, and endpoint-type violations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from topotemp_fd.graph.knowledge_graph import DeviceKnowledgeGraph, KGEdge

REWIRED_RELATIONS: Tuple[str, ...] = ("connected-to", "insertion-point-of")


@dataclass(frozen=True)
class RelationRewiringStats:
    """Audit statistics for a single relation family during rewiring."""

    relation: str
    canonical_facts: int
    proposals: int
    accepted_swaps: int
    changed_original_facts: int


@dataclass(frozen=True)
class RewiringReport:
    """Summary of the matched degree-preserving rewiring control."""

    seed: int
    per_relation: Dict[str, RelationRewiringStats]
    total_e_fact: int
    total_proposals: int
    total_accepted_swaps: int
    total_changed_facts: int
    changed_insertion_point_incoming_mp_edges: int
    total_insertion_point_incoming_mp_edges: int


def _rewire_single_relation(
    edges: List[Tuple[str, str]],
    node_types: Dict[str, str],
    rng: np.random.Generator,
    swaps_per_edge: int,
    max_proposals_per_edge: int,
) -> Tuple[List[Tuple[str, str]], int, int]:
    """Apply degree-preserving double-edge swaps to a single relation's directed edge list.

    Given two edges (u1, v1) and (u2, v2), a double-edge swap replaces them with
    (u1, v2) and (u2, v1), strictly preserving every node's out-degree and in-degree
    under this relation.
    """
    current: List[Tuple[str, str]] = list(edges)
    edge_set: Set[Tuple[str, str]] = set(current)
    m = len(current)
    if m < 2:
        return current, 0, 0

    target_swaps = swaps_per_edge * m
    max_proposals = max_proposals_per_edge * m
    proposals = 0
    accepted = 0

    while accepted < target_swaps and proposals < max_proposals:
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m - 1))
        if j >= i:
            j += 1
        proposals += 1

        u1, v1 = current[i]
        u2, v2 = current[j]

        # Reject no-op swaps where endpoints already coincide.
        if u1 == u2 or v1 == v2:
            continue

        new_e1 = (u1, v2)
        new_e2 = (u2, v1)

        # Reject self-loops.
        if new_e1[0] == new_e1[1] or new_e2[0] == new_e2[1]:
            continue

        # Reject endpoint-type violations (guaranteed when all edges share source/target types,
        # checked explicitly for safety).
        if (
            node_types[new_e1[0]] != node_types[u1]
            or node_types[new_e1[1]] != node_types[v1]
            or node_types[new_e2[0]] != node_types[u2]
            or node_types[new_e2[1]] != node_types[v2]
        ):
            continue

        # Reject duplicate directed edges.
        if new_e1 in edge_set or new_e2 in edge_set or new_e1 == new_e2:
            continue

        edge_set.remove((u1, v1))
        edge_set.remove((u2, v2))
        edge_set.add(new_e1)
        edge_set.add(new_e2)
        current[i] = new_e1
        current[j] = new_e2
        accepted += 1

    return current, proposals, accepted


def _incoming_mp_edges_for_insertion_points(kg: DeviceKnowledgeGraph) -> Set[Tuple[str, str, str]]:
    """Collect directed incoming E_mp triples (source, relation, target) ending at insertion points."""
    ip_ids = {n.node_id for n in kg.nodes if n.node_type == "insertion_point"}
    incoming: Set[Tuple[str, str, str]] = set()
    for e in kg.fact_edges:
        if e.target in ip_ids:
            incoming.add((e.source, e.relation, e.target))
        if e.source in ip_ids:
            incoming.add((e.target, f"inv:{e.relation}", e.source))
    return incoming


def rewire_winding_topology(
    kg: DeviceKnowledgeGraph,
    seed: int = 2026,
    swaps_per_edge: int = 10,
    max_proposals_per_edge: int = 100,
) -> Tuple[DeviceKnowledgeGraph, RewiringReport]:
    """Create a degree-preserving rewired copy of the device knowledge graph.

    Only `connected-to` and `insertion-point-of` relations are rewired; all other
    canonical relations and node attributes remain unchanged.
    """
    rng = np.random.default_rng(seed)
    node_types = {n.node_id: n.node_type for n in kg.nodes}

    edges_by_rel: Dict[str, List[KGEdge]] = {}
    for edge in kg.edges:
        edges_by_rel.setdefault(edge.relation, []).append(edge)

    new_edges: List[KGEdge] = []
    per_rel_stats: Dict[str, RelationRewiringStats] = {}

    for rel, rel_edges in edges_by_rel.items():
        if rel in REWIRED_RELATIONS:
            orig_pairs = [(e.source, e.target) for e in rel_edges]
            rewired_pairs, proposals, accepted = _rewire_single_relation(
                edges=orig_pairs,
                node_types=node_types,
                rng=rng,
                swaps_per_edge=swaps_per_edge,
                max_proposals_per_edge=max_proposals_per_edge,
            )

            # Verify strict relation-specific in-degree and out-degree preservation.
            assert Counter(u for u, _ in orig_pairs) == Counter(u for u, _ in rewired_pairs), (
                f"Out-degree sequence altered for relation {rel}."
            )
            assert Counter(v for _, v in orig_pairs) == Counter(v for _, v in rewired_pairs), (
                f"In-degree sequence altered for relation {rel}."
            )

            changed = len(set(orig_pairs) - set(rewired_pairs))
            per_rel_stats[rel] = RelationRewiringStats(
                relation=rel,
                canonical_facts=len(orig_pairs),
                proposals=proposals,
                accepted_swaps=accepted,
                changed_original_facts=changed,
            )
            for u, v in rewired_pairs:
                new_edges.append(
                    KGEdge(
                        source=u,
                        relation=rel,
                        target=v,
                        in_e_fact=True,
                        source_evidence=f"Degree-preserving rewired control (seed={seed})",
                    )
                )
        else:
            new_edges.extend(rel_edges)
            if rel != "observed-by":
                per_rel_stats[rel] = RelationRewiringStats(
                    relation=rel,
                    canonical_facts=len(rel_edges),
                    proposals=0,
                    accepted_swaps=0,
                    changed_original_facts=0,
                )

    rewired_kg = DeviceKnowledgeGraph(nodes=list(kg.nodes), edges=new_edges)

    orig_in_mp = _incoming_mp_edges_for_insertion_points(kg)
    new_in_mp = _incoming_mp_edges_for_insertion_points(rewired_kg)
    changed_in_mp = len(orig_in_mp - new_in_mp)

    report = RewiringReport(
        seed=seed,
        per_relation=per_rel_stats,
        total_e_fact=len(rewired_kg.fact_edges),
        total_proposals=sum(s.proposals for s in per_rel_stats.values()),
        total_accepted_swaps=sum(s.accepted_swaps for s in per_rel_stats.values()),
        total_changed_facts=sum(s.changed_original_facts for s in per_rel_stats.values()),
        changed_insertion_point_incoming_mp_edges=changed_in_mp,
        total_insertion_point_incoming_mp_edges=len(orig_in_mp),
    )
    return rewired_kg, report
