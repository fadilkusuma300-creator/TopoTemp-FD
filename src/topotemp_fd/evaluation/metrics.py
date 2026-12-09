"""Classification, localization, physical partial-match, and paired significance metrics.

Implements:
  - Six-class metrics: Accuracy, Macro-F1, Balanced Accuracy, MCC, per-class F1,
    and confusion matrix (Sokolova & Lapalme, 2009; Gorodkin, 2004).
  - Location metrics: True-class Oracle exact match, End-to-End exact match,
    at-least-one-endpoint overlap rate, and winding-pair match rate. The overlap
    rate includes exact-pair matches and is not an exactly-one-endpoint accuracy.
  - Fold-specific training-frequency majority references (class-only and class-ZF).
  - Paired McNemar significance test for comparing two models on identical OOF records.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from topotemp_fd.constants import FAULT_CLASSES, INSERTION_POINT_META, canonicalize_pos_pair
from topotemp_fd.data.dataset import FaultRecord
from topotemp_fd.data.splits import OuterFoldSplit


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, object]:
    """Compute six-class evaluation metrics and confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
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


def _winding_pair(pair: Tuple[str, str]) -> Tuple[str, str]:
    w1 = str(INSERTION_POINT_META[pair[0]]["winding"])
    w2 = str(INSERTION_POINT_META[pair[1]]["winding"])
    return (w1, w2) if w1 <= w2 else (w2, w1)


def compute_location_metrics(
    true_classes: Sequence[int],
    pred_classes: Sequence[int],
    true_pos_pairs: Sequence[Tuple[str, str]],
    pred_e2e_pairs: Sequence[Tuple[str, str]],
    pred_oracle_pairs: Sequence[Tuple[str, str]],
) -> Dict[str, object]:
    """Compute Oracle, End-to-End, partial-overlap, and winding-level location metrics.

    End-to-end exact match requires BOTH correct fault-class prediction AND exact
    unordered endpoint-pair equality. ``e2e_partial_endpoint_rate`` counts records
    with at least one predicted endpoint in common with the true pair; exact-pair
    matches are included in this rate.
    """
    n = len(true_pos_pairs)
    oracle_hits = 0
    e2e_hits = 0
    e2e_partial_endpoint_hits = 0
    e2e_winding_hits = 0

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
        if set(ep) & set(tp):
            e2e_partial_endpoint_hits += 1
        if _winding_pair(ep) == _winding_pair(tp):
            e2e_winding_hits += 1

    return {
        "n_records": n,
        "oracle_correct": oracle_hits,
        "oracle_accuracy": float(oracle_hits / n) if n else 0.0,
        "e2e_correct": e2e_hits,
        "e2e_exact_match": float(e2e_hits / n) if n else 0.0,
        "e2e_partial_endpoint_hits": e2e_partial_endpoint_hits,
        "e2e_partial_endpoint_rate": float(e2e_partial_endpoint_hits / n) if n else 0.0,
        "e2e_winding_hits": e2e_winding_hits,
        "e2e_winding_match_rate": float(e2e_winding_hits / n) if n else 0.0,
    }


def _select_majority_pair(counts: Counter) -> Tuple[str, str]:
    """Select highest-frequency POS pair using fixed lexicographic tie-breaking."""
    return min(counts.keys(), key=lambda p: (-counts[p], p[0], p[1]))


def compute_majority_references(
    records: Sequence[FaultRecord],
    outer_folds: Sequence[OuterFoldSplit],
) -> Dict[str, object]:
    """Compute fold-specific class-only and class-ZF development-set majority references."""
    total_cls_hits = 0
    total_cls_zf_hits = 0
    per_fold: List[Dict[str, object]] = []
    cls_stratum_hits: Dict[str, List[int]] = defaultdict(list)
    cls_zf_stratum_hits: Dict[Tuple[str, float], List[int]] = defaultdict(list)

    for fold in outer_folds:
        cls_counts: Dict[str, Counter] = defaultdict(Counter)
        cls_zf_counts: Dict[Tuple[str, float], Counter] = defaultdict(Counter)

        for idx in fold.dev_indices:
            m = records[idx].meta
            cls_counts[m.fault_class][m.pos_pair] += 1
            cls_zf_counts[(m.fault_class, round(m.zf, 4))][m.pos_pair] += 1

        cls_majority = {c: _select_majority_pair(cnt) for c, cnt in cls_counts.items()}
        cls_zf_majority = {k: _select_majority_pair(cnt) for k, cnt in cls_zf_counts.items()}

        fold_cls_hits = 0
        fold_cls_zf_hits = 0
        for idx in fold.held_out_indices:
            m = records[idx].meta
            pred_c = cls_majority.get(m.fault_class)
            pred_cz = cls_zf_majority.get((m.fault_class, round(m.zf, 4)))
            hit_c = int(pred_c == m.pos_pair) if pred_c is not None else 0
            hit_cz = int(pred_cz == m.pos_pair) if pred_cz is not None else 0
            fold_cls_hits += hit_c
            fold_cls_zf_hits += hit_cz
            cls_stratum_hits[m.fault_class].append(hit_c)
            cls_zf_stratum_hits[(m.fault_class, round(m.zf, 4))].append(hit_cz)

        total_cls_hits += fold_cls_hits
        total_cls_zf_hits += fold_cls_zf_hits
        per_fold.append(
            {
                "fold": fold.fold_idx,
                "condition": fold.held_out_condition,
                "n": len(fold.held_out_indices),
                "class_majority_correct": fold_cls_hits,
                "class_zf_majority_correct": fold_cls_zf_hits,
            }
        )

    n_total = len(records)
    macro_six_class = float(np.mean([np.mean(v) for v in cls_stratum_hits.values()]))
    macro_ten_stratum = float(np.mean([np.mean(v) for v in cls_zf_stratum_hits.values()]))

    return {
        "n_records": n_total,
        "class_majority_correct": total_cls_hits,
        "class_majority_rate": float(total_cls_hits / n_total) if n_total else 0.0,
        "class_macro_majority_rate": macro_six_class,
        "class_zf_majority_correct": total_cls_zf_hits,
        "class_zf_majority_rate": float(total_cls_zf_hits / n_total) if n_total else 0.0,
        "class_zf_macro_majority_rate": macro_ten_stratum,
        "per_fold": per_fold,
    }


def mcnemar_paired_test(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> Dict[str, object]:
    """Run paired McNemar significance test comparing binary correctness of model A vs model B.

    Reports both the exact two-sided binomial p-value (recommended for small discordant
    counts) and the continuity-corrected chi-squared p-value.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Paired correctness arrays must have identical shapes.")

    n_10 = int(np.sum(a & ~b))  # A correct, B incorrect
    n_01 = int(np.sum(~a & b))  # A incorrect, B correct
    n_disc = n_10 + n_01

    if n_disc == 0:
        exact_p = 1.0
        chi2_stat = 0.0
        chi2_p = 1.0
    else:
        exact_p = float(binomtest(min(n_10, n_01), n_disc, p=0.5, alternative="two-sided").pvalue)
        chi2_stat = float(((abs(n_10 - n_01) - 1.0) ** 2) / n_disc) if abs(n_10 - n_01) >= 1 else 0.0
        chi2_p = float(chi2.sf(chi2_stat, df=1))

    return {
        "n_records": int(len(a)),
        "a_correct": int(a.sum()),
        "b_correct": int(b.sum()),
        "diff_rate": float((a.sum() - b.sum()) / len(a)) if len(a) else 0.0,
        "n_10_a_only": n_10,
        "n_01_b_only": n_01,
        "exact_p_value": exact_p,
        "chi2_corrected_stat": chi2_stat,
        "chi2_corrected_p_value": chi2_p,
    }
