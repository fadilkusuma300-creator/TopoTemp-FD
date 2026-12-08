"""Post-hoc statistical and diagnostic analysis of saved out-of-fold predictions.

Computes from saved OOF prediction JSON files:
  - Paired McNemar significance tests between any two models on identical records.
  - Per-fold condition-level accuracy and localization breakdown.
  - Physical error anatomy (exact pair match, single-endpoint hit rate, winding-pair match).
  - Class-impedance (Class, ZF) stratum breakdown.

Usage:
    python scripts/analyze_predictions.py \
        --primary outputs/relation_aware_kg_seed2026.json \
        --compare outputs/tcn_44_seed2026.json outputs/attribute_endpoint_id_seed2026.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topotemp_fd.constants import canonicalize_pos_pair  # noqa: E402
from topotemp_fd.evaluation.metrics import (  # noqa: E402
    compute_location_metrics,
    mcnemar_paired_test,
)


def _load_oof(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["predictions"] = sorted(data["predictions"], key=lambda r: int(r["record_idx"]))
    return data


def _class_correct_flags(preds: List[Dict[str, object]]) -> List[bool]:
    return [int(r["pred_class_idx"]) == int(r["true_class_idx"]) for r in preds]


def _e2e_correct_flags(preds: List[Dict[str, object]]) -> List[bool]:
    return [
        (int(r["pred_class_idx"]) == int(r["true_class_idx"]))
        and (
            canonicalize_pos_pair(r["pred_pos_e2e"][0], r["pred_pos_e2e"][1])
            == canonicalize_pos_pair(r["true_pos"][0], r["true_pos"][1])
        )
        for r in preds
    ]


def _oracle_correct_flags(preds: List[Dict[str, object]]) -> List[bool]:
    return [
        canonicalize_pos_pair(r["pred_pos_oracle"][0], r["pred_pos_oracle"][1])
        == canonicalize_pos_pair(r["true_pos"][0], r["true_pos"][1])
        for r in preds
    ]


def summarize_per_fold(preds: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_fold: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for row in preds:
        by_fold[int(row["fold"])].append(row)

    rows: List[Dict[str, object]] = []
    for fold_id in sorted(by_fold.keys()):
        items = by_fold[fold_id]
        n = len(items)
        cls_ok = sum(int(r["pred_class_idx"]) == int(r["true_class_idx"]) for r in items)
        entry: Dict[str, object] = {
            "fold": fold_id,
            "torque": items[0]["torque"],
            "speed": items[0]["speed"],
            "n": n,
            "class_correct": cls_ok,
            "class_accuracy": cls_ok / n,
        }
        if "pred_pos_e2e" in items[0]:
            loc = compute_location_metrics(
                true_classes=[int(r["true_class_idx"]) for r in items],
                pred_classes=[int(r["pred_class_idx"]) for r in items],
                true_pos_pairs=[tuple(r["true_pos"]) for r in items],
                pred_e2e_pairs=[tuple(r["pred_pos_e2e"]) for r in items],
                pred_oracle_pairs=[tuple(r["pred_pos_oracle"]) for r in items],
            )
            entry.update(
                {
                    "oracle_correct": loc["oracle_correct"],
                    "oracle_accuracy": loc["oracle_accuracy"],
                    "e2e_correct": loc["e2e_correct"],
                    "e2e_exact_match": loc["e2e_exact_match"],
                    "e2e_partial_endpoint_rate": loc["e2e_partial_endpoint_rate"],
                    "e2e_winding_match_rate": loc["e2e_winding_match_rate"],
                }
            )
        rows.append(entry)
    return rows


def summarize_class_zf_strata(preds: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_stratum: Dict[Tuple[str, float], List[Dict[str, object]]] = defaultdict(list)
    for row in preds:
        by_stratum[(str(row["true_class"]), round(float(row["zf"]), 4))].append(row)

    rows: List[Dict[str, object]] = []
    for cls_name, zf in sorted(by_stratum.keys()):
        items = by_stratum[(cls_name, zf)]
        n = len(items)
        cls_ok = sum(int(r["pred_class_idx"]) == int(r["true_class_idx"]) for r in items)
        oracle_ok = sum(
            canonicalize_pos_pair(r["pred_pos_oracle"][0], r["pred_pos_oracle"][1])
            == canonicalize_pos_pair(r["true_pos"][0], r["true_pos"][1])
            for r in items
        )
        e2e_ok = sum(
            (int(r["pred_class_idx"]) == int(r["true_class_idx"]))
            and (
                canonicalize_pos_pair(r["pred_pos_e2e"][0], r["pred_pos_e2e"][1])
                == canonicalize_pos_pair(r["true_pos"][0], r["true_pos"][1])
            )
            for r in items
        )
        rows.append(
            {
                "fault_class": cls_name,
                "zf": zf,
                "n": n,
                "class_correct": cls_ok,
                "class_accuracy": cls_ok / n,
                "oracle_correct": oracle_ok,
                "oracle_accuracy": oracle_ok / n,
                "e2e_correct": e2e_ok,
                "e2e_exact_match": e2e_ok / n,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute paired McNemar statistics and fold/stratum diagnostics from OOF predictions."
    )
    parser.add_argument("--primary", type=Path, required=True, help="Primary model OOF JSON file.")
    parser.add_argument(
        "--compare",
        type=Path,
        nargs="*",
        default=[],
        help="Optional baseline OOF JSON files for paired McNemar comparison against --primary.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON path to save report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    primary_data = _load_oof(args.primary)
    primary_preds = primary_data["predictions"]

    report: Dict[str, object] = {
        "primary_model": primary_data["summary"]["model"],
        "summary": primary_data["summary"],
        "per_fold": summarize_per_fold(primary_preds),
    }

    primary_has_loc = "pred_pos_e2e" in primary_preds[0]
    if primary_has_loc:
        report["class_zf_strata"] = summarize_class_zf_strata(primary_preds)

    if args.compare:
        primary_cls = _class_correct_flags(primary_preds)
        primary_e2e = _e2e_correct_flags(primary_preds) if primary_has_loc else None
        primary_oracle = _oracle_correct_flags(primary_preds) if primary_has_loc else None

        paired_results: Dict[str, object] = {}
        for comp_path in args.compare:
            comp_data = _load_oof(comp_path)
            comp_preds = comp_data["predictions"]
            if [r["record_idx"] for r in primary_preds] != [r["record_idx"] for r in comp_preds]:
                raise ValueError(f"Record alignment mismatch between {args.primary} and {comp_path}.")
            comp_key = comp_path.stem
            comp_entry: Dict[str, object] = {
                "model": str(comp_data["summary"]["model"]),
                "seed": comp_data["summary"].get("seed"),
                "class_mcnemar": mcnemar_paired_test(primary_cls, _class_correct_flags(comp_preds)),
            }
            if primary_has_loc and "pred_pos_e2e" in comp_preds[0]:
                assert primary_e2e is not None and primary_oracle is not None
                comp_entry["e2e_mcnemar"] = mcnemar_paired_test(
                    primary_e2e, _e2e_correct_flags(comp_preds)
                )
                comp_entry["oracle_mcnemar"] = mcnemar_paired_test(
                    primary_oracle, _oracle_correct_flags(comp_preds)
                )
            paired_results[comp_key] = comp_entry
        report["paired_comparisons"] = paired_results

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
