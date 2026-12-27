"""52-dimensional record-level statistical feature extractor for tabular baselines.

Feature layout (computed over the aligned 12-channel full recording):
  - Per-channel statistics (12 channels x 4 = 48 features):
      mean, standard deviation, RMS, and peak-to-peak range.
  - Cross-phase electrical descriptors (4 features):
      CV_I: population std of [RMS(Ia), RMS(Ib), RMS(Ic)] divided by their mean;
      CV_V: population std of [RMS(Va), RMS(Vb), RMS(Vc)] divided by their mean;
      mean_rho_I: arithmetic mean of pairwise Pearson correlations (Ia-Ib, Ib-Ic, Ic-Ia);
      mean_rho_V: arithmetic mean of pairwise Pearson correlations (Va-Vb, Vb-Vc, Vc-Va).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from topotemp_fd.data.dataset import FaultRecord


def _safe_pearson(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Pearson correlation safely, returning 0.0 for constant signals."""
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= eps:
        return 0.0
    corr = float(np.dot(xm, ym) / denom)
    return float(np.clip(corr, -1.0, 1.0))


def extract_record_features_52d(signals: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Extract the 52-dimensional statistical descriptor vector from a [T, 12] signal array."""
    if signals.ndim != 2 or signals.shape[1] != 12:
        raise ValueError(f"Expected 12-channel array of shape [T, 12], got {signals.shape}.")

    x = signals.astype(np.float64, copy=False)

    # 48 per-channel features: mean, std, rms, peak-to-peak
    means = x.mean(axis=0)
    stds = x.std(axis=0, ddof=0)
    rms = np.sqrt(np.mean(np.square(x), axis=0))
    ptp = np.ptp(x, axis=0)
    per_channel = np.stack([means, stds, rms, ptp], axis=1).reshape(-1)  # [48]

    # Cross-phase RMS coefficients of variation (population std / mean).
    rms_i = rms[0:3]
    mean_rms_i = float(rms_i.mean())
    cv_i = float(rms_i.std(ddof=0) / mean_rms_i) if mean_rms_i > eps else 0.0

    rms_v = rms[3:6]
    mean_rms_v = float(rms_v.mean())
    cv_v = float(rms_v.std(ddof=0) / mean_rms_v) if mean_rms_v > eps else 0.0

    # Cross-phase pairwise Pearson correlation means.
    mean_rho_i = (
        _safe_pearson(x[:, 0], x[:, 1], eps)
        + _safe_pearson(x[:, 1], x[:, 2], eps)
        + _safe_pearson(x[:, 2], x[:, 0], eps)
    ) / 3.0
    mean_rho_v = (
        _safe_pearson(x[:, 3], x[:, 4], eps)
        + _safe_pearson(x[:, 4], x[:, 5], eps)
        + _safe_pearson(x[:, 5], x[:, 3], eps)
    ) / 3.0

    cross_phase = np.array([cv_i, cv_v, mean_rho_i, mean_rho_v], dtype=np.float64)
    return np.concatenate([per_channel, cross_phase], axis=0).astype(np.float32)


def extract_record_feature_matrix(records: Sequence[FaultRecord]) -> np.ndarray:
    """Extract a [N, 52] float32 feature matrix for a list of Bench C fault records."""
    return np.stack([extract_record_features_52d(r.signals) for r in records], axis=0)
