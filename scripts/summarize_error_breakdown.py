"""Summarize pooled error breakdown and row-normalized confusion matrix across runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topotemp_fd.constants import FAULT_CLASSES  # noqa: E402


def _load_predictions(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    predictions = sorted(data.get("predictions", []), key=lambda row: int(row["record_idx"]))
    if not predictions or "pred_pos_e2e" not in predictions[0]:
        raise ValueError(f"The file {path} does not contain endpoint predictions.")
    data["predictions"] = predictions
    return data


def _norm_pair(pair: Sequence[str]) -> tuple[str, str]:
    a, b = sorted(str(x).strip().upper() for x in pair)
    return (a, b)


def summarize_error_breakdown(paths: Sequence[Path]) -> Dict[str, object]:
    if not paths:
        raise ValueError("At least one prediction file is required.")

    runs = [_load_predictions(path) for path in paths]
    models = {str(run.get("summary", {}).get("model", "")) for run in runs}
    if len(models) != 1:
        raise ValueError("All prediction files must belong to the same model.")
    model_name = models.pop()

    seeds = [int(run["summary"]["seed"]) for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Each input file must represent a distinct initialization seed.")

    num_classes = len(FAULT_CLASSES)
    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)

    cls_ok_pair_ok = 0
    cls_ok_pair_err = 0
    cls_err_oracle_ok = 0
    cls_err_oracle_err = 0

    for run in runs:
        for row in run["predictions"]:
            yt = int(row["true_class_idx"])
            yp = int(row["pred_class_idx"])
            cm_total[yt, yp] += 1

            true_p = _norm_pair(row["true_pos"])
            e2e_p = _norm_pair(row["pred_pos_e2e"])
            ora_p = _norm_pair(row["pred_pos_oracle"])

            if yp == yt:
                if e2e_p == true_p:
                    cls_ok_pair_ok += 1
                else:
                    cls_ok_pair_err += 1
            else:
                if ora_p == true_p:
                    cls_err_oracle_ok += 1
                else:
                    cls_err_oracle_err += 1

    total = cls_ok_pair_ok + cls_ok_pair_err + cls_err_oracle_ok + cls_err_oracle_err
    cls_ok = cls_ok_pair_ok + cls_ok_pair_err
    cls_err = cls_err_oracle_ok + cls_err_oracle_err

    row_sums = cm_total.sum(axis=1, keepdims=True)
    cm_row_pct = np.where(row_sums > 0, (cm_total / np.maximum(row_sums, 1)) * 100.0, 0.0)

    return {
        "model": model_name,
        "seeds": seeds,
        "n_runs": len(runs),
        "total_predictions": total,
        "class_correct": cls_ok,
        "class_incorrect": cls_err,
        "breakdown": {
            "class_correct_pair_correct": {
                "count": cls_ok_pair_ok,
                "overall_ratio": cls_ok_pair_ok / total,
                "conditional_ratio": cls_ok_pair_ok / max(cls_ok, 1),
            },
            "class_correct_pair_incorrect": {
                "count": cls_ok_pair_err,
                "overall_ratio": cls_ok_pair_err / total,
                "conditional_ratio": cls_ok_pair_err / max(cls_ok, 1),
            },
            "class_incorrect_oracle_correct": {
                "count": cls_err_oracle_ok,
                "overall_ratio": cls_err_oracle_ok / total,
                "conditional_ratio": cls_err_oracle_ok / max(cls_err, 1),
            },
            "class_incorrect_oracle_incorrect": {
                "count": cls_err_oracle_err,
                "overall_ratio": cls_err_oracle_err / total,
                "conditional_ratio": cls_err_oracle_err / max(cls_err, 1),
            },
        },
        "class_names": list(FAULT_CLASSES),
        "confusion_matrix_counts": cm_total.tolist(),
        "confusion_matrix_row_percent": np.round(cm_row_pct, 2).tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize pooled error breakdown and confusion matrix across seed runs."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="Per-seed prediction JSON files.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = summarize_error_breakdown(args.predictions)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
