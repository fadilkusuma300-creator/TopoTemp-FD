"""Summarize end-to-end localization across the four operating-condition groups."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _load_predictions(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("summary", {}).get("model") != "relation_aware_kg":
        raise ValueError(f"Expected TopoTemp-FD predictions in {path}.")
    predictions = sorted(data.get("predictions", []), key=lambda row: int(row["record_idx"]))
    if not predictions or "pred_pos_e2e" not in predictions[0]:
        raise ValueError(f"The file {path} does not contain endpoint predictions.")
    data["predictions"] = predictions
    return data


def _condition_key(row: Dict[str, object]) -> Tuple[float, float]:
    return round(float(row["torque"]), 4), round(float(row["speed"]), 4)


def _assign_condition_groups(
    conditions: Sequence[Tuple[float, float]],
) -> Dict[Tuple[float, float], str]:
    speed_values = {speed for _, speed in conditions}
    min_speed = min(speed_values)
    max_speed = max(speed_values)
    assignments: Dict[Tuple[float, float], str] = {}

    for condition in conditions:
        torque, speed = condition
        torque_seen = any(t == torque and s != speed for t, s in conditions)
        speed_seen = any(s == speed and t != torque for t, s in conditions)
        if torque_seen and speed_seen:
            group = "both_margins_seen"
        elif not torque_seen and speed_seen:
            group = "unseen_torque_known_speed"
        elif not speed_seen and speed in (min_speed, max_speed):
            group = "unseen_boundary_speed"
        elif not speed_seen:
            group = "unseen_internal_speed"
        else:
            raise ValueError(f"Condition {condition} does not fit the defined exposure groups.")
        assignments[condition] = group

    return assignments


def _is_e2e_correct(row: Dict[str, object]) -> bool:
    true_pair = tuple(sorted(str(x) for x in row["true_pos"]))
    pred_pair = tuple(sorted(str(x) for x in row["pred_pos_e2e"]))
    return int(row["pred_class_idx"]) == int(row["true_class_idx"]) and pred_pair == true_pair


def _mean_sd(values: Sequence[float]) -> Dict[str, Optional[float]]:
    vals = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
    }


def summarize_condition_groups(paths: Sequence[Path]) -> Dict[str, object]:
    if len(paths) < 2:
        raise ValueError("At least two seed files are required to summarize seed variability.")

    runs = [_load_predictions(path) for path in paths]
    seeds = [int(run["summary"]["seed"]) for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Each input file must represent a distinct initialization seed.")

    first_rows = runs[0]["predictions"]
    record_ids = [int(row["record_idx"]) for row in first_rows]
    conditions = sorted({_condition_key(row) for row in first_rows})
    condition_groups = _assign_condition_groups(conditions)

    per_seed: List[Dict[str, Dict[str, float]]] = []
    for run in runs:
        rows = run["predictions"]
        current_ids = [int(row["record_idx"]) for row in rows]
        if current_ids != record_ids:
            raise ValueError("Out-of-fold record alignment differs across initialization seeds.")
        grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for row in rows:
            key = _condition_key(row)
            if key not in condition_groups:
                raise ValueError(f"Unexpected operating condition {key}.")
            grouped[condition_groups[key]].append(row)

        seed_summary: Dict[str, Dict[str, float]] = {}
        for group_name, group_rows in grouped.items():
            correct = sum(_is_e2e_correct(row) for row in group_rows)
            seed_summary[group_name] = {
                "n_records": float(len(group_rows)),
                "correct": float(correct),
                "accuracy": float(correct / len(group_rows)),
            }
        per_seed.append(seed_summary)

    expected_group_counts = {
        "both_margins_seen": 216,
        "unseen_torque_known_speed": 70,
        "unseen_internal_speed": 202,
        "unseen_boundary_speed": 130,
    }
    group_names = (
        "both_margins_seen",
        "unseen_torque_known_speed",
        "unseen_internal_speed",
        "unseen_boundary_speed",
    )
    group_summary: Dict[str, object] = {}
    for name in group_names:
        available = [seed_result[name] for seed_result in per_seed if name in seed_result]
        if not available:
            raise ValueError(f"No held-out conditions were assigned to group '{name}'.")
        counts = {int(item["n_records"]) for item in available}
        if len(counts) != 1:
            raise ValueError(f"Record counts differ across seeds for group '{name}'.")
        n_records = counts.pop()
        if n_records != expected_group_counts[name]:
            raise ValueError(
                f"Group '{name}' contains {n_records} records; the fixed Bench C protocol expects "
                f"{expected_group_counts[name]}."
            )
        group_summary[name] = {
            "n_records": n_records,
            "correct": _mean_sd([item["correct"] for item in available]),
            "e2e_exact_match": _mean_sd([item["accuracy"] for item in available]),
        }

    return {
        "model": "relation_aware_kg",
        "seeds": seeds,
        "n_runs": len(runs),
        "condition_group_definitions": {
            "both_margins_seen": "The held-out torque and speed values both occur in other operating conditions.",
            "unseen_torque_known_speed": "The held-out torque value is absent from development conditions while its speed value is present.",
            "unseen_internal_speed": "The held-out speed value is absent from development conditions and is neither the minimum nor maximum observed speed.",
            "unseen_boundary_speed": "The held-out speed value is absent from development conditions and is the minimum or maximum observed speed.",
        },
        "condition_assignments": [
            {"torque": torque, "speed": speed, "group": condition_groups[(torque, speed)]}
            for torque, speed in conditions
        ],
        "groups": group_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize TopoTemp-FD end-to-end localization by operating-condition exposure group."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="Per-seed relation_aware_kg JSON files.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = summarize_condition_groups(args.predictions)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
