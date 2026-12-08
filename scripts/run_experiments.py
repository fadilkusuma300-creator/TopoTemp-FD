"""Run nine-fold leave-one-condition-out evaluation on Bench C.

Examples:
    python scripts/run_experiments.py --model relation_aware_kg
    python scripts/run_experiments.py --model all --seeds 2026
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topotemp_fd.data.dataset import load_bench_c_records  # noqa: E402
from topotemp_fd.data.splits import iter_outer_loco_folds  # noqa: E402
from topotemp_fd.evaluation.metrics import compute_majority_references  # noqa: E402
from topotemp_fd.evaluation.trainer import run_loco_evaluation  # noqa: E402

ALL_MODELS: List[str] = [
    # Six-class baselines
    "decision_tree",
    "random_forest",
    "xgboost",
    "rbf_svm",
    "1d_cnn",
    "inception_time",
    "litemv",
    "tcn",
    "temporal_transformer",
    "multirocket_hydra",
    # Input ablations
    "tcn_no_angle",
    "tcn_no_condition",
    # Direct 44-class baselines
    "tcn_44",
    "xgboost_44",
    # Joint hierarchical controls and full relation-aware KG model
    "attribute_only",
    "attribute_endpoint_id",
    "two_layer_gcn",
    "rewired_kg",
    "relation_aware_kg",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nine-fold leave-one-torque-speed-condition-out evaluation on Bench C."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override dataset directory containing Bench C CSV recordings.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="relation_aware_kg",
        choices=ALL_MODELS + ["all"],
        help="Model or ablation configuration to evaluate.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="One or more random initialization seeds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory for saving summary metrics and out-of-fold predictions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.dataset_dir is not None:
        dataset_dir = args.dataset_dir
    else:
        cfg_dir = Path(cfg["data"]["dataset_dir"])
        dataset_dir = cfg_dir if cfg_dir.is_absolute() else ROOT / cfg_dir
    records = load_bench_c_records(dataset_dir)
    outer_folds = list(iter_outer_loco_folds(records))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    majority_refs = compute_majority_references(records, outer_folds)
    with (args.output_dir / "majority_references.json").open("w", encoding="utf-8") as f:
        json.dump(majority_refs, f, indent=2)

    target_models = ALL_MODELS if args.model == "all" else [args.model]
    seeds = args.seeds if args.seeds is not None else [int(cfg["training"]["seed"])]

    for model_name in target_models:
        for seed in seeds:
            result = run_loco_evaluation(records=records, model_name=model_name, cfg=cfg, seed=seed)
            out_file = args.output_dir / f"{model_name}_seed{seed}.json"
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)

            cls_m = result["summary"]["classification"]
            msg = (
                f"[{model_name} | seed={seed}] "
                f"Acc={cls_m['accuracy']:.4f}, Macro-F1={cls_m['macro_f1']:.4f}, "
                f"BalAcc={cls_m['balanced_accuracy']:.4f}, MCC={cls_m['mcc']:.4f}"
            )
            if "location" in result["summary"]:
                loc_m = result["summary"]["location"]
                msg += (
                    f" | Oracle={loc_m['oracle_correct']}/{loc_m['n_records']} "
                    f"({loc_m['oracle_accuracy']:.4f}), "
                    f"E2E={loc_m['e2e_correct']}/{loc_m['n_records']} "
                    f"({loc_m['e2e_exact_match']:.4f})"
                )
            print(msg)


if __name__ == "__main__":
    main()
