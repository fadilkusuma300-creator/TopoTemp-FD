"""Classification and hierarchical endpoint-localization metrics."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from topotemp_fd.constants import FAULT_CLASSES, canonicalize_pos_pair


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, object]:
    """Compute the six-class metrics reported in the manuscript."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError("Classification targets and predictions must be non-empty 1-D arrays of equal length.")

    labels = list(range(len(FAULT_CLASSES)))
    per_class_vals = f1_score(yt, yp, labels=labels, average=None, zero_division=0)
    per_class_f1 = {
        FAULT_CLASSES[i]: float(per_class_vals[i]) for i in range(len(FAULT_CLASSES))
    }
    cm = confusion_matrix(yt, yp, labels=labels)

    return {
        "n_records": int(len(yt)),
        "correct": int((yt == yp).sum()),
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }


def compute_location_metrics(
    true_classes: Sequence[int],
    pred_classes: Sequence[int],
    true_pos_pairs: Sequence[Tuple[str, str]],
    pred_e2e_pairs: Sequence[Tuple[str, str]],
    pred_oracle_pairs: Sequence[Tuple[str, str]],
) -> Dict[str, object]:
    """Compute true-class Oracle and end-to-end exact endpoint-pair accuracy."""
    lengths = {
        len(true_classes),
        len(pred_classes),
        len(true_pos_pairs),
        len(pred_e2e_pairs),
        len(pred_oracle_pairs),
    }
    if len(lengths) != 1 or not true_pos_pairs:
        raise ValueError("All localization arrays must have the same non-zero length.")

    n = len(true_pos_pairs)
    oracle_hits = 0
    e2e_hits = 0

    for yt, yp, true_p, e2e_p, ora_p in zip(
        true_classes, pred_classes, true_pos_pairs, pred_e2e_pairs, pred_oracle_pairs
    ):
        tp = canonicalize_pos_pair(true_p[0], true_p[1])
        ep = canonicalize_pos_pair(e2e_p[0], e2e_p[1])
        op = canonicalize_pos_pair(ora_p[0], ora_p[1])

        if op == tp:
            oracle_hits += 1
        if int(yp) == int(yt) and ep == tp:
            e2e_hits += 1

    return {
        "n_records": n,
        "oracle_correct": oracle_hits,
        "oracle_accuracy": float(oracle_hits / n),
        "e2e_correct": e2e_hits,
        "e2e_exact_match": float(e2e_hits / n),
    }
