"""Run nine-fold leave-one-condition-out evaluation on Bench C."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topotemp_fd.data.dataset import load_bench_c_records  # noqa: E402
from topotemp_fd.evaluation.trainer import run_loco_evaluation  # noqa: E402

ALL_MODELS: List[str] = [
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
    "tcn_no_angle",
    "tcn_no_condition",
    "tcn_44",
    "xgboost_44",
    "attribute_only",
    "attribute_endpoint_id",
    "two_layer_gcn",
    "rewired_kg",
    "relation_aware_kg",
]

REPEATED_SEED_MODELS = {
    "tcn",
    "tcn_44",
    "attribute_only",
    "attribute_endpoint_id",
    "two_layer_gcn",
    "rewired_kg",
    "relation_aware_kg",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nine-fold leave-one-torque-speed-condition-out evaluation on Bench C."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override the directory containing Bench C CSV recordings.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="relation_aware_kg",
        choices=ALL_MODELS + ["all"],
        help="Model or configuration to evaluate.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override initialization seeds. The default protocol uses five seeds for the repeated-seed models and one run for fixed-point baselines.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory for per-seed predictions and aggregate summaries.",
    )
    return parser.parse_args()


def _mean_sd(values: Sequence[float]) -> Dict[str, Optional[float]]:
    vals = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
    }


def aggregate_seed_results(results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate repeated runs using the sample standard deviation."""
    if not results:
        raise ValueError("At least one run is required for aggregation.")

    summaries = [result["summary"] for result in results]
    cls_keys = ("correct", "accuracy", "macro_f1", "balanced_accuracy", "mcc")
    classification = {
        "n_records": int(summaries[0]["classification"]["n_records"]),
        **{
            key: _mean_sd([float(summary["classification"][key]) for summary in summaries])
            for key in cls_keys
        },
    }
    class_names = list(summaries[0]["classification"]["per_class_f1"].keys())
    classification["per_class_f1"] = {
        name: _mean_sd(
            [float(summary["classification"]["per_class_f1"][name]) for summary in summaries]
        )
        for name in class_names
    }

    aggregate: Dict[str, object] = {
        "model": summaries[0]["model"],
        "seeds": [int(summary["seed"]) for summary in summaries],
        "n_runs": len(summaries),
        "classification": classification,
    }
    if "location" in summaries[0]:
        loc_keys = ("oracle_correct", "oracle_accuracy", "e2e_correct", "e2e_exact_match")
        aggregate["location"] = {
            "n_records": int(summaries[0]["location"]["n_records"]),
            **{
                key: _mean_sd([float(summary["location"][key]) for summary in summaries])
                for key in loc_keys
            },
        }
    return aggregate


def _model_seeds(
    model_name: str,
    args: argparse.Namespace,
    cfg: Dict[str, object],
    all_models_requested: bool,
) -> List[int]:
    if args.seeds is not None:
        if all_models_requested and model_name not in REPEATED_SEED_MODELS:
            return [int(args.seeds[0])]
        return [int(seed) for seed in args.seeds]

    training_cfg = cfg["training"]
    if model_name in REPEATED_SEED_MODELS:
        return [int(seed) for seed in training_cfg["repeated_seeds"]]
    return [int(training_cfg["seed"])]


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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_models = ALL_MODELS if args.model == "all" else [args.model]

    for model_name in target_models:
        seeds = _model_seeds(model_name, args, cfg, all_models_requested=args.model == "all")
        model_results: List[Dict[str, object]] = []
        for seed in seeds:
            result = run_loco_evaluation(
                records=records,
                model_name=model_name,
                cfg=cfg,
                seed=seed,
            )
            out_file = args.output_dir / f"{model_name}_seed{seed}.json"
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            model_results.append(result)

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

        aggregate = aggregate_seed_results(model_results)
        summary_file = args.output_dir / f"{model_name}_summary.json"
        with summary_file.open("w", encoding="utf-8") as f:
            json.dump(aggregate, f, indent=2)


if __name__ == "__main__":
    main()
