"""Construct, verify, and export the fixed device knowledge graph and rewiring control.

Usage:
    python scripts/build_knowledge_graph.py --output-dir data/knowledge_graph
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topotemp_fd.graph.knowledge_graph import (  # noqa: E402
    build_device_knowledge_graph,
    summarize_graph_schema,
)
from topotemp_fd.graph.rewiring import rewire_winding_topology  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and export the 51-node, 81-fact stator winding knowledge graph."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "knowledge_graph",
        help="Destination directory for JSON graph exports.",
    )
    parser.add_argument(
        "--rewiring-seed",
        type=int,
        default=2026,
        help="Random seed for the degree-preserving winding-topology control.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kg = build_device_knowledge_graph()
    kg.export_json(args.output_dir)

    schema = summarize_graph_schema(kg)
    _, rewiring_report = rewire_winding_topology(kg, seed=args.rewiring_seed)

    summary = {
        "schema": schema,
        "rewiring_control": {
            "seed": rewiring_report.seed,
            "total_e_fact": rewiring_report.total_e_fact,
            "total_proposals": rewiring_report.total_proposals,
            "total_accepted_swaps": rewiring_report.total_accepted_swaps,
            "total_changed_facts": rewiring_report.total_changed_facts,
            "changed_insertion_point_incoming_mp_edges": (
                rewiring_report.changed_insertion_point_incoming_mp_edges
            ),
            "total_insertion_point_incoming_mp_edges": (
                rewiring_report.total_insertion_point_incoming_mp_edges
            ),
            "per_relation": {
                rel: {
                    "canonical_facts": st.canonical_facts,
                    "proposals": st.proposals,
                    "accepted_swaps": st.accepted_swaps,
                    "changed_original_facts": st.changed_original_facts,
                }
                for rel, st in rewiring_report.per_relation.items()
            },
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
