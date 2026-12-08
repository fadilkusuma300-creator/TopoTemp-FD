"""Evaluation metrics, statistical significance tests, and leak-free LOCO training."""

from topotemp_fd.evaluation.metrics import (
    compute_classification_metrics,
    compute_location_metrics,
    compute_majority_references,
    mcnemar_paired_test,
)

__all__ = [
    "compute_classification_metrics",
    "compute_location_metrics",
    "compute_majority_references",
    "mcnemar_paired_test",
    "run_loco_evaluation",
]


def __getattr__(name: str):
    if name == "run_loco_evaluation":
        from topotemp_fd.evaluation.trainer import run_loco_evaluation

        return run_loco_evaluation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
