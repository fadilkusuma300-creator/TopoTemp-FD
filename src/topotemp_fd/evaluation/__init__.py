"""Evaluation metrics and leak-free leave-one-condition-out training."""

from topotemp_fd.evaluation.metrics import (
    compute_classification_metrics,
    compute_location_metrics,
)

__all__ = [
    "compute_classification_metrics",
    "compute_location_metrics",
    "run_loco_evaluation",
]


def __getattr__(name: str):
    if name == "run_loco_evaluation":
        from topotemp_fd.evaluation.trainer import run_loco_evaluation

        return run_loco_evaluation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
