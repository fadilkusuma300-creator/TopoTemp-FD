"""Bench C CSV loader, periodic rotor angle encoding, standardization, and windowing.

Every record is processed strictly at the file level before windowing so that
overlapping windows of the same recording never cross data-partition boundaries.
Dedicated fault-branch current (I_fault), fault flags, and raw timestamps are
excluded from all model inputs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from topotemp_fd.constants import (
    ANGLE_COLUMN_ALIASES,
    ANGLE_INDICES,
    CONDITION_INDICES,
    CONTINUOUS_STANDARDIZE_INDICES,
    ELECTRICAL_CHANNEL_ALIASES,
    EXCLUDED_COLUMNS,
    FAULT_CLASS_TO_IDX,
    SPEED_COLUMN_ALIASES,
    TIME_COLUMN_ALIASES,
    TORQUE_COLUMN_ALIASES,
    canonicalize_pos_pair,
    is_physically_compatible,
)

# Regex patterns aligned with Tominaga et al. (2024), Fig. 7 naming convention.
_TYPE_PATTERN = re.compile(
    r"TYPE_(INTERBRANCH_A|INTERTURN_[ABC]|AB|AC)(?=_|\b)", re.IGNORECASE
)
_POS_PATTERN = re.compile(r"POS_(D\d{2})[_-](D\d{2})(?=_|\b)", re.IGNORECASE)
_ZF_PATTERN = re.compile(r"ZF_(\d+(?:[.,]\d+)?)", re.IGNORECASE)
_TRQ_PATTERN = re.compile(r"TRQ_(\d+(?:[.,]\d+)?)", re.IGNORECASE)
_SPD_PATTERN = re.compile(r"SPD_(\d+(?:[.,]\d+)?)", re.IGNORECASE)
_ID_PATTERN = re.compile(r"ID_([A-Za-z0-9]+)", re.IGNORECASE)


@dataclass(frozen=True)
class RecordMetadata:
    """Structured metadata parsed from a Bench C CSV filename."""

    file_path: Path
    fault_class: str
    fault_class_idx: int
    pos_pair: Tuple[str, str]
    zf: float
    torque: float
    speed: float
    trial_id: str

    @property
    def pos_label(self) -> str:
        return f"{self.pos_pair[0]}_{self.pos_pair[1]}"

    @property
    def condition_key(self) -> Tuple[float, float]:
        return (round(self.torque, 4), round(self.speed, 4))

    @property
    def config_group_key(self) -> Tuple[str, Tuple[str, str], float, float, float]:
        """Unbreakable configuration group unit: (TYPE, POS, ZF, TRQ, SPD)."""
        return (
            self.fault_class,
            self.pos_pair,
            round(self.zf, 4),
            round(self.torque, 4),
            round(self.speed, 4),
        )


@dataclass
class FaultRecord:
    """Single full-record sample holding the aligned 12-channel sequence and metadata."""

    record_idx: int
    meta: RecordMetadata
    # Array of shape [num_samples, 12]:
    #   [Ia, Ib, Ic, Va, Vb, Vc, If, Inp, sin(phi), cos(phi), G_Spd_ref, G_Torque]
    signals: np.ndarray
    duration_sec: float


@dataclass
class WindowedRecord:
    """Fixed-length overlapping windows for one record with valid-position masks."""

    record_idx: int
    windows: np.ndarray  # [num_windows, num_channels, window_size]
    valid_mask: np.ndarray  # [num_windows, window_size], bool
    fault_class_idx: int
    pos_pair: Tuple[str, str]
    pos_idx: int = -1


class NonFaultFilenameError(ValueError):
    """Raised when a CSV filename does not match the Bench C fault-record schema."""


def parse_bench_c_filename(file_path: str | Path) -> RecordMetadata:
    """Parse TYPE, unordered POS pair, ZF, TRQ, SPD, and ID tokens from a Bench C filename."""
    path = Path(file_path)
    stem = path.stem

    type_match = _TYPE_PATTERN.search(stem)
    pos_match = _POS_PATTERN.search(stem)
    zf_match = _ZF_PATTERN.search(stem)
    trq_match = _TRQ_PATTERN.search(stem)
    spd_match = _SPD_PATTERN.search(stem)
    id_match = _ID_PATTERN.search(stem)

    if not all([type_match, pos_match, zf_match, trq_match, spd_match]):
        raise NonFaultFilenameError(
            f"Filename does not match Bench C fault metadata schema: '{path.name}'."
        )

    fault_class = type_match.group(1).upper()
    if fault_class not in FAULT_CLASS_TO_IDX:
        raise NonFaultFilenameError(f"Unsupported fault class '{fault_class}' in '{path.name}'.")

    pos_pair = canonicalize_pos_pair(pos_match.group(1), pos_match.group(2))
    if not is_physically_compatible(fault_class, pos_pair):
        raise ValueError(
            f"Endpoint pair {pos_pair} violates physical winding compatibility for class {fault_class}."
        )

    zf = float(zf_match.group(1).replace(",", "."))
    torque = float(trq_match.group(1).replace(",", "."))
    speed = float(spd_match.group(1).replace(",", "."))
    trial_id = id_match.group(1) if id_match else "01"

    return RecordMetadata(
        file_path=path,
        fault_class=fault_class,
        fault_class_idx=FAULT_CLASS_TO_IDX[fault_class],
        pos_pair=pos_pair,
        zf=zf,
        torque=torque,
        speed=speed,
        trial_id=trial_id,
    )


def _resolve_column(columns: Sequence[str], aliases: Sequence[str], label: str) -> str:
    """Resolve the first matching CSV column header from a tuple of known aliases."""
    col_lookup = {c.strip(): c for c in columns}
    for alias in aliases:
        if alias in col_lookup:
            return col_lookup[alias]
    lower_lookup = {c.strip().lower(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lower_lookup:
            return lower_lookup[alias.lower()]
    raise KeyError(f"Required column '{label}' (aliases={aliases}) not found in CSV headers.")


def load_single_record(
    file_path: str | Path,
    record_idx: int,
    meta: Optional[RecordMetadata] = None,
) -> FaultRecord:
    """Load one Bench C CSV recording and construct its aligned 12-channel array."""
    record_meta = meta if meta is not None else parse_bench_c_filename(file_path)
    df = pd.read_csv(record_meta.file_path)
    df.columns = [c.strip() for c in df.columns]

    # Record duration is computed solely for descriptive auditing; Time is never fed to models.
    duration_sec = 0.0
    for time_alias in TIME_COLUMN_ALIASES:
        if time_alias in df.columns:
            time_vals = df[time_alias].to_numpy(dtype=np.float64)
            if len(time_vals) >= 2:
                duration_sec = float(time_vals[-1] - time_vals[0])
            break

    # Extract the 8 electrical measurement channels.
    elec_arrays: List[np.ndarray] = []
    selected_cols: List[str] = []
    for canonical_name, aliases in ELECTRICAL_CHANNEL_ALIASES:
        col_name = _resolve_column(df.columns, aliases, canonical_name)
        selected_cols.append(col_name)
        elec_arrays.append(df[col_name].to_numpy(dtype=np.float32))

    # Extract rotor angle and encode periodically as [sin(phi_t), cos(phi_t)].
    angle_col = _resolve_column(df.columns, ANGLE_COLUMN_ALIASES, "Ang_enc_cur")
    selected_cols.append(angle_col)
    phi = df[angle_col].to_numpy(dtype=np.float32)
    sin_phi = np.sin(phi, dtype=np.float32)
    cos_phi = np.cos(phi, dtype=np.float32)

    # Extract operating-condition channels (G_Spd_ref, G_Torque).
    # If absent in a CSV variant, fall back to filename condition metadata repeated across steps.
    n_samples = len(phi)
    try:
        spd_col = _resolve_column(df.columns, SPEED_COLUMN_ALIASES, "G_Spd_ref")
        selected_cols.append(spd_col)
        spd = df[spd_col].to_numpy(dtype=np.float32)
    except KeyError:
        spd = np.full(n_samples, record_meta.speed, dtype=np.float32)

    try:
        trq_col = _resolve_column(df.columns, TORQUE_COLUMN_ALIASES, "G_Torque")
        selected_cols.append(trq_col)
        trq = df[trq_col].to_numpy(dtype=np.float32)
    except KeyError:
        trq = np.full(n_samples, record_meta.torque, dtype=np.float32)

    # Guard against accidental inclusion of excluded fields.
    excluded_lower = {c.lower() for c in EXCLUDED_COLUMNS}
    for col in selected_cols:
        if col.lower() in excluded_lower:
            raise RuntimeError(f"Excluded column '{col}' entered the feature pipeline.")

    signals = np.stack(elec_arrays + [sin_phi, cos_phi, spd, trq], axis=1).astype(np.float32)
    if not np.all(np.isfinite(signals)):
        raise ValueError(f"Non-finite values detected in '{record_meta.file_path.name}'.")

    return FaultRecord(
        record_idx=record_idx,
        meta=record_meta,
        signals=signals,
        duration_sec=duration_sec,
    )


def load_bench_c_records(dataset_dir: str | Path) -> List[FaultRecord]:
    """Discover and load all Bench C fault CSV recordings in deterministic filename order."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Bench C directory not found: '{root}'. "
            "Obtain Generators-Dataset (Tominaga et al., 2024; DOI: 10.1016/j.dib.2024.111018; "
            "https://github.com/InnovaPower/MitDev-Eletrica, commit "
            "b091742bb802e675887cfc49b4cd6f8792e04a9e) and place "
            "GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED in this path."
        )

    csv_files = sorted(root.rglob("*.csv"))
    records: List[FaultRecord] = []
    for path in csv_files:
        try:
            meta = parse_bench_c_filename(path)
        except NonFaultFilenameError:
            continue
        records.append(load_single_record(path, record_idx=len(records), meta=meta))

    if not records:
        raise RuntimeError(f"No valid Bench C fault CSV files found under '{root}'.")
    return records


def select_channel_indices(
    drop_angle: bool = False,
    drop_condition: bool = False,
) -> Tuple[int, ...]:
    """Return active input channel indices for full 12-channel or input-ablation variants."""
    indices = list(range(12))
    if drop_angle:
        indices = [i for i in indices if i not in ANGLE_INDICES]
    if drop_condition:
        indices = [i for i in indices if i not in CONDITION_INDICES]
    return tuple(indices)


class ChannelStandardizer:
    """Training-only z-score standardizer for continuous record channels.

    Standardization statistics are computed strictly across all time samples of
    the training-partition records to prevent any data leakage from validation
    or held-out operating conditions.
    """

    def __init__(self, standardize_angle_components: bool = False, eps: float = 1e-6) -> None:
        self.standardize_angle_components = standardize_angle_components
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.active_mask_: Optional[np.ndarray] = None

    def fit(self, records: Sequence[FaultRecord]) -> "ChannelStandardizer":
        if not records:
            raise ValueError("Cannot fit ChannelStandardizer on an empty record sequence.")
        n_channels = records[0].signals.shape[1]
        sum_c = np.zeros(n_channels, dtype=np.float64)
        sum_sq_c = np.zeros(n_channels, dtype=np.float64)
        total_steps = 0

        for rec in records:
            x = rec.signals.astype(np.float64)
            sum_c += x.sum(axis=0)
            sum_sq_c += np.square(x).sum(axis=0)
            total_steps += x.shape[0]

        mean = sum_c / max(total_steps, 1)
        var = np.maximum(sum_sq_c / max(total_steps, 1) - np.square(mean), 0.0)
        std = np.sqrt(var)
        std = np.where(std < self.eps, 1.0, std)

        mask = np.zeros(n_channels, dtype=bool)
        if self.standardize_angle_components:
            mask[:] = True
        else:
            for idx in CONTINUOUS_STANDARDIZE_INDICES:
                if idx < n_channels:
                    mask[idx] = True

        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)
        self.active_mask_ = mask
        return self

    def transform_array(self, signals: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.active_mask_ is None:
            raise RuntimeError("ChannelStandardizer must be fit before transform.")
        out = signals.astype(np.float32, copy=True)
        out[:, self.active_mask_] = (
            out[:, self.active_mask_] - self.mean_[self.active_mask_]
        ) / self.std_[self.active_mask_]
        return out


def window_record(
    signals: np.ndarray,
    window_size: int = 512,
    stride: int = 256,
    channel_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a single record into overlapping fixed-length windows with tail zero-padding.

    For a record of length N:
      - If N <= window_size: K = 1 window.
      - If N > window_size:  K = ceil((N - window_size) / stride) + 1 windows.
    Original samples are marked True in `valid_mask`; zero-padded tail positions
    are marked False so masked pooling uses only original samples.

    Returns:
        windows: Float32 array of shape [K, C, window_size].
        valid_mask: Bool array of shape [K, window_size].
    """
    if channel_indices is not None:
        seq = signals[:, list(channel_indices)]
    else:
        seq = signals

    n_samples, n_channels = seq.shape
    if n_samples <= window_size:
        n_windows = 1
    else:
        n_windows = math.ceil((n_samples - window_size) / stride) + 1

    windows = np.zeros((n_windows, n_channels, window_size), dtype=np.float32)
    valid_mask = np.zeros((n_windows, window_size), dtype=bool)

    for w_idx in range(n_windows):
        start = w_idx * stride
        end = min(start + window_size, n_samples)
        valid_len = end - start
        if valid_len <= 0:
            break
        windows[w_idx, :, :valid_len] = seq[start:end].T
        valid_mask[w_idx, :valid_len] = True

    return windows, valid_mask


def build_windowed_records(
    records: Sequence[FaultRecord],
    standardizer: ChannelStandardizer,
    window_size: int = 512,
    stride: int = 256,
    channel_indices: Optional[Sequence[int]] = None,
    pos_to_idx: Optional[Dict[Tuple[str, str], int]] = None,
) -> List[WindowedRecord]:
    """Standardize and window a partition of records strictly after record-level splitting."""
    windowed: List[WindowedRecord] = []
    for rec in records:
        norm_signals = standardizer.transform_array(rec.signals)
        wins, mask = window_record(
            norm_signals,
            window_size=window_size,
            stride=stride,
            channel_indices=channel_indices,
        )
        pos_idx = pos_to_idx.get(rec.meta.pos_pair, -1) if pos_to_idx is not None else -1
        windowed.append(
            WindowedRecord(
                record_idx=rec.record_idx,
                windows=wins,
                valid_mask=mask,
                fault_class_idx=rec.meta.fault_class_idx,
                pos_pair=rec.meta.pos_pair,
                pos_idx=pos_idx,
            )
        )
    return windowed


def collate_windowed_records(batch: Sequence[WindowedRecord]) -> Dict[str, object]:
    """Pad variable-window-count records into a uniform mini-batch tensor dictionary."""
    import torch

    batch_size = len(batch)
    max_windows = max(item.windows.shape[0] for item in batch)
    n_channels = batch[0].windows.shape[1]
    win_len = batch[0].windows.shape[2]

    windows_tensor = torch.zeros((batch_size, max_windows, n_channels, win_len), dtype=torch.float32)
    sample_mask = torch.zeros((batch_size, max_windows, win_len), dtype=torch.bool)
    window_mask = torch.zeros((batch_size, max_windows), dtype=torch.bool)
    class_targets = torch.zeros(batch_size, dtype=torch.long)
    pos_targets = torch.zeros(batch_size, dtype=torch.long)
    record_indices: List[int] = []
    pos_pairs: List[Tuple[str, str]] = []

    for b_idx, item in enumerate(batch):
        k = item.windows.shape[0]
        windows_tensor[b_idx, :k] = torch.from_numpy(item.windows)
        sample_mask[b_idx, :k] = torch.from_numpy(item.valid_mask)
        window_mask[b_idx, :k] = True
        class_targets[b_idx] = item.fault_class_idx
        pos_targets[b_idx] = item.pos_idx
        record_indices.append(item.record_idx)
        pos_pairs.append(item.pos_pair)

    return {
        "windows": windows_tensor,
        "sample_mask": sample_mask,
        "window_mask": window_mask,
        "class_targets": class_targets,
        "pos_targets": pos_targets,
        "record_indices": record_indices,
        "pos_pairs": pos_pairs,
    }
