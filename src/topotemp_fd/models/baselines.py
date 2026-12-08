"""Baseline neural, tabular, and convolutional-kernel classifiers for Bench C.

Includes:
  - Neural sequence classifiers:
      * TCNClassifier (6-class TCN and 44-class direct location TCN-44)
      * CNN1DClassifier (1D-CNN)
      * InceptionTimeMember (used in a five-member probability ensemble)
      * LITEMVClassifier (lightweight multivariate depthwise-separable inception network)
      * TemporalTransformerClassifier (2-layer Transformer encoder)
  - Tabular and convolutional-kernel classifiers:
      * Decision Tree, Random Forest, XGBoost (6-class & 44-class), RBF-SVM
      * MultiRocket-Hydra with Ridge linear head
"""

from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from topotemp_fd.models.tcn import TemporalEvidenceEncoder, masked_mean_max_pool_1d


def _conv1d_same_pad(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    """Apply explicit symmetric/asymmetric zero padding before Conv1d to preserve length."""
    k = conv.kernel_size[0]
    d = conv.dilation[0]
    total_pad = (k - 1) * d
    left = total_pad // 2
    right = total_pad - left
    if total_pad > 0:
        x = F.pad(x, (left, right))
    return conv(x)


class TCNClassifier(nn.Module):
    """Standalone TCN classifier supporting both 6-class fault and 44-class POS prediction."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 12,
        hidden_channels: int = 64,
        kernel_size: int = 5,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = TemporalEvidenceEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
        )
        self.head = nn.Linear(self.encoder.record_dim, num_classes)

    def forward(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encoder(windows, sample_mask, window_mask)
        return self.head(z)


class CNN1DClassifier(nn.Module):
    """Three-layer 1D-CNN record classifier with valid-window filtering and masked pooling."""

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 12,
        channels: int = 64,
        kernel_size: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, channels, kernel_size)
        self.bn1 = nn.BatchNorm1d(channels)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(channels, channels, kernel_size)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop2 = nn.Dropout(dropout)

        self.conv3 = nn.Conv1d(channels, channels, kernel_size)
        self.bn3 = nn.BatchNorm1d(channels)
        self.drop3 = nn.Dropout(dropout)

        self.act = nn.ReLU(inplace=True)
        self.window_dim = channels * 2
        self.head = nn.Linear(channels * 4, num_classes)

    def _encode_valid_windows(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act(self.bn1(_conv1d_same_pad(x, self.conv1))))
        h = self.drop2(self.act(self.bn2(_conv1d_same_pad(h, self.conv2))))
        h = self.drop3(self.act(self.bn3(_conv1d_same_pad(h, self.conv3))))
        return h

    def forward(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_k, n_ch, win_len = windows.shape
        flat_w = windows.reshape(bsz * max_k, n_ch, win_len)
        flat_sm = sample_mask.reshape(bsz * max_k, win_len)
        valid = window_mask.reshape(bsz * max_k)

        w_repr_flat = windows.new_zeros((bsz * max_k, self.window_dim))
        if valid.any():
            h = self._encode_valid_windows(flat_w[valid])
            w_repr_flat[valid] = masked_mean_max_pool_1d(h, flat_sm[valid])

        w_repr = w_repr_flat.reshape(bsz, max_k, self.window_dim)
        z = masked_mean_max_pool_1d(w_repr.transpose(1, 2), window_mask)
        return self.head(z)


class _InceptionModule(nn.Module):
    """Single multi-scale InceptionTime block (Ismail-Fawaz et al., 2020)."""

    def __init__(
        self,
        in_channels: int,
        nb_filters: int = 32,
        kernel_sizes: Sequence[int] = (10, 20, 40),
        bottleneck_channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            if in_channels > 1
            else nn.Identity()
        )
        branch_in = bottleneck_channels if in_channels > 1 else in_channels
        self.conv_branches = nn.ModuleList(
            [nn.Conv1d(branch_in, nb_filters, kernel_size=k, bias=False) for k in kernel_sizes]
        )
        self.maxpool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False),
        )
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.out_channels = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_b = self.bottleneck(x)
        outs = [_conv1d_same_pad(x_b, conv) for conv in self.conv_branches]
        outs.append(self.maxpool_branch(x))
        return self.drop(self.act(self.bn(torch.cat(outs, dim=1))))


class InceptionTimeMember(nn.Module):
    """Single InceptionTime network (depth=6, filters=32, kernels=(10,20,40))."""

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 12,
        depth: int = 6,
        nb_filters: int = 32,
        kernel_sizes: Sequence[int] = (10, 20, 40),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.modules_list = nn.ModuleList()
        self.shortcuts = nn.ModuleList()

        ch_in = in_channels
        res_in = in_channels
        for d in range(depth):
            mod = _InceptionModule(
                in_channels=ch_in,
                nb_filters=nb_filters,
                kernel_sizes=kernel_sizes,
                dropout=dropout,
            )
            self.modules_list.append(mod)
            ch_in = mod.out_channels
            if (d + 1) % 3 == 0:
                self.shortcuts.append(
                    nn.Sequential(
                        nn.Conv1d(res_in, ch_in, kernel_size=1, bias=False),
                        nn.BatchNorm1d(ch_in),
                    )
                )
                res_in = ch_in

        self.act = nn.ReLU(inplace=True)
        self.window_dim = ch_in * 2
        self.head = nn.Linear(ch_in * 4, num_classes)

    def forward(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_k, n_ch, win_len = windows.shape
        flat_w = windows.reshape(bsz * max_k, n_ch, win_len)
        flat_sm = sample_mask.reshape(bsz * max_k, win_len)
        valid = window_mask.reshape(bsz * max_k)

        w_repr_flat = windows.new_zeros((bsz * max_k, self.window_dim))
        if valid.any():
            x = flat_w[valid]
            res = x
            sc_idx = 0
            for d, mod in enumerate(self.modules_list):
                x = mod(x)
                if (d + 1) % 3 == 0:
                    x = self.act(x + self.shortcuts[sc_idx](res))
                    res = x
                    sc_idx += 1
            w_repr_flat[valid] = masked_mean_max_pool_1d(x, flat_sm[valid])

        w_repr = w_repr_flat.reshape(bsz, max_k, self.window_dim)
        z = masked_mean_max_pool_1d(w_repr.transpose(1, 2), window_mask)
        return self.head(z)


class LITEMVClassifier(nn.Module):
    """Lightweight multivariate depthwise-separable multi-scale CNN (Ismail-Fawaz et al., 2025b)."""

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 12,
        nb_filters: int = 32,
        kernel_sizes: Sequence[int] = (6, 12, 24),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.dw_branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels,
                    in_channels,
                    kernel_size=k,
                    groups=in_channels,
                    bias=False,
                )
                for k in kernel_sizes
            ]
        )
        self.pw_branches = nn.ModuleList(
            [nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False) for _ in kernel_sizes]
        )
        stem_out = nb_filters * len(kernel_sizes)
        self.stem_bn = nn.BatchNorm1d(stem_out)
        self.act = nn.ReLU(inplace=True)

        self.dw1 = nn.Conv1d(stem_out, stem_out, kernel_size=9, groups=stem_out, bias=False)
        self.pw1 = nn.Conv1d(stem_out, nb_filters, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(nb_filters)

        self.dw2 = nn.Conv1d(
            nb_filters, nb_filters, kernel_size=9, dilation=2, groups=nb_filters, bias=False
        )
        self.pw2 = nn.Conv1d(nb_filters, nb_filters, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(nb_filters)

        self.drop = nn.Dropout(dropout)
        self.window_dim = nb_filters * 2
        self.head = nn.Linear(nb_filters * 4, num_classes)

    def _encode_valid_windows(self, x: torch.Tensor) -> torch.Tensor:
        stem = [pw(_conv1d_same_pad(x, dw)) for dw, pw in zip(self.dw_branches, self.pw_branches)]
        h = self.act(self.stem_bn(torch.cat(stem, dim=1)))
        h = self.act(self.bn1(self.pw1(_conv1d_same_pad(h, self.dw1))))
        h = self.act(self.bn2(self.pw2(_conv1d_same_pad(h, self.dw2))))
        return h

    def forward(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_k, n_ch, win_len = windows.shape
        flat_w = windows.reshape(bsz * max_k, n_ch, win_len)
        flat_sm = sample_mask.reshape(bsz * max_k, win_len)
        valid = window_mask.reshape(bsz * max_k)

        w_repr_flat = windows.new_zeros((bsz * max_k, self.window_dim))
        if valid.any():
            h = self._encode_valid_windows(flat_w[valid])
            w_repr_flat[valid] = masked_mean_max_pool_1d(h, flat_sm[valid])

        w_repr = w_repr_flat.reshape(bsz, max_k, self.window_dim)
        z = self.drop(masked_mean_max_pool_1d(w_repr.transpose(1, 2), window_mask))
        return self.head(z)


class TemporalTransformerClassifier(nn.Module):
    """Multivariate time-series Transformer encoder (Zerveas et al., 2021)."""

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 12,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        patch_stride: int = 8,
        base_window_size: int = 512,
    ) -> None:
        super().__init__()
        self.patch_stride = patch_stride
        self.input_proj = nn.Conv1d(
            in_channels, d_model, kernel_size=patch_stride, stride=patch_stride
        )
        base_patches = max(1, base_window_size // patch_stride)
        self.pos_emb = nn.Parameter(torch.zeros(1, base_patches, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.window_dim = d_model * 2
        self.head = nn.Linear(d_model * 4, num_classes)

    def _get_pos_emb(self, seq_len: int) -> torch.Tensor:
        if seq_len == self.pos_emb.shape[1]:
            return self.pos_emb
        if seq_len < self.pos_emb.shape[1]:
            return self.pos_emb[:, :seq_len, :]
        # Linearly interpolate learned positional embeddings when evaluated on longer windows.
        interp = F.interpolate(
            self.pos_emb.transpose(1, 2), size=seq_len, mode="linear", align_corners=False
        )
        return interp.transpose(1, 2)

    def forward(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_k, n_ch, win_len = windows.shape
        flat_w = windows.reshape(bsz * max_k, n_ch, win_len)
        flat_sm = sample_mask.reshape(bsz * max_k, win_len)
        valid = window_mask.reshape(bsz * max_k)

        w_repr_flat = windows.new_zeros((bsz * max_k, self.window_dim))
        if valid.any():
            tokens = self.input_proj(flat_w[valid]).transpose(1, 2)  # [N_valid, L', d_model]
            seq_len = tokens.shape[1]
            tokens = tokens + self._get_pos_emb(seq_len)

            trimmed_len = seq_len * self.patch_stride
            patch_mask = (
                flat_sm[valid, :trimmed_len]
                .reshape(-1, seq_len, self.patch_stride)
                .any(dim=-1)
            )
            safe_key_pad = ~patch_mask
            empty_rows = ~patch_mask.any(dim=-1)
            if empty_rows.any():
                safe_key_pad = safe_key_pad.clone()
                safe_key_pad[empty_rows, 0] = False

            h = self.encoder(tokens, src_key_padding_mask=safe_key_pad)
            w_repr_flat[valid] = masked_mean_max_pool_1d(h.transpose(1, 2), patch_mask)

        w_repr = w_repr_flat.reshape(bsz, max_k, self.window_dim)
        z = masked_mean_max_pool_1d(w_repr.transpose(1, 2), window_mask)
        return self.head(z)


# Hyperparameter search spaces for inner-validation Macro-F1 selection.
TABULAR_PARAM_GRIDS: Dict[str, Dict[str, Sequence[object]]] = {
    "decision_tree": {
        "max_depth": (None, 8, 16, 24),
        "min_samples_leaf": (1, 2, 4),
        "min_samples_split": (2, 5, 10),
    },
    "random_forest": {
        "n_estimators": (300, 500, 800),
        "max_features": ("sqrt", "log2"),
        "min_samples_leaf": (1, 2, 4),
    },
    "rbf_svm": {
        "C": (0.1, 1.0, 10.0, 100.0),
        "gamma": ("scale", 0.01, 0.1, 1.0),
        "class_weight": ("balanced", None),
    },
    "xgboost": {
        "n_estimators": (200, 400, 600),
        "max_depth": (3, 5, 7),
        "learning_rate": (0.01, 0.05, 0.1),
        "subsample": (0.8, 1.0),
        "colsample_bytree": (0.8, 1.0),
    },
    "xgboost_44": {
        "n_estimators": (200, 400, 600),
        "max_depth": (3, 5, 7),
        "learning_rate": (0.01, 0.05, 0.1),
    },
}


def expand_param_grid(model_name: str) -> List[Dict[str, object]]:
    """Expand the hyperparameter search dictionary for a tabular baseline into candidate configs."""
    grid = TABULAR_PARAM_GRIDS[model_name]
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]


def build_tabular_baseline(
    model_name: str,
    num_classes: int = 6,
    seed: int = 2026,
    params: Optional[Dict[str, object]] = None,
):
    """Instantiate scikit-learn or XGBoost tabular classifiers."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    cfg = dict(params or {})
    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=cfg.get("max_depth", 16),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
            min_samples_split=int(cfg.get("min_samples_split", 2)),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=seed,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(cfg.get("n_estimators", 500)),
            max_features=cfg.get("max_features", "sqrt"),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "rbf_svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        C=float(cfg.get("C", 10.0)),
                        gamma=cfg.get("gamma", "scale"),
                        class_weight=cfg.get("class_weight", "balanced"),
                        probability=True,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_name in ("xgboost", "xgboost_44"):
        import xgboost as xgb

        return xgb.XGBClassifier(
            n_estimators=int(cfg.get("n_estimators", 400)),
            max_depth=int(cfg.get("max_depth", 3)),
            learning_rate=float(cfg.get("learning_rate", 0.05)),
            subsample=float(cfg.get("subsample", 0.8)),
            colsample_bytree=float(cfg.get("colsample_bytree", 0.8)),
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported tabular baseline: '{model_name}'.")


def compute_inverse_frequency_sample_weights(y: np.ndarray) -> np.ndarray:
    """Compute balanced inverse-frequency sample weights strictly from training labels."""
    classes, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    n_cls = float(len(classes))
    weight_map = {int(c): total / (n_cls * float(cnt)) for c, cnt in zip(classes, counts)}
    return np.array([weight_map[int(lbl)] for lbl in y], dtype=np.float32)


def _resample_sequences_to_3d(seqs: List[np.ndarray], target_len: int) -> np.ndarray:
    """Resample variable-length [T, C] sequences to uniform [N, C, target_len] arrays."""
    n_ch = seqs[0].shape[1]
    arr = np.empty((len(seqs), n_ch, target_len), dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_len)
    for i, s in enumerate(seqs):
        if s.shape[0] == target_len:
            arr[i] = s.T
        else:
            src_x = np.linspace(0.0, 1.0, s.shape[0])
            for c in range(n_ch):
                arr[i, c] = np.interp(dst_x, src_x, s[:, c])
    return arr


def fit_predict_multirocket_hydra(
    inner_train_sequences: List[np.ndarray],
    inner_train_labels: np.ndarray,
    inner_val_sequences: List[np.ndarray],
    inner_val_labels: np.ndarray,
    dev_sequences: List[np.ndarray],
    dev_labels: np.ndarray,
    eval_sequences: List[np.ndarray],
    num_classes: int = 6,
    alpha_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    seed: int = 2026,
) -> Tuple[np.ndarray, float]:
    """Fit MultiRocket-Hydra with group-safe inner-validation alpha selection.

    Stage A selects Ridge alpha strictly on (inner_train -> inner_val) by Macro-F1,
    computing the resampling length and StandardScaler solely from inner_train.
    Stage B refits on full outer-dev (computing resampling length and scaler solely
    from outer-dev) and predicts on the held-out operating condition.
    """
    from aeon.transformations.collection.convolution_based import MultiRocketHydra
    from sklearn.linear_model import RidgeClassifier
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler

    labels = list(range(num_classes))

    # Stage A: inner-train fit & inner-validation Macro-F1 selection.
    inner_len = min(seq.shape[0] for seq in inner_train_sequences)
    x_itr = _resample_sequences_to_3d(inner_train_sequences, inner_len)
    x_iva = _resample_sequences_to_3d(inner_val_sequences, inner_len)

    inner_tf = MultiRocketHydra(random_state=seed)
    f_itr = inner_tf.fit_transform(x_itr)
    f_iva = inner_tf.transform(x_iva)

    inner_scaler = StandardScaler()
    f_itr_s = inner_scaler.fit_transform(f_itr)
    f_iva_s = inner_scaler.transform(f_iva)

    best_alpha = float(alpha_grid[0])
    best_f1 = -1.0
    for alpha in alpha_grid:
        clf = RidgeClassifier(alpha=float(alpha), class_weight="balanced")
        clf.fit(f_itr_s, inner_train_labels)
        val_pred = clf.predict(f_iva_s)
        score = float(f1_score(inner_val_labels, val_pred, labels=labels, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_alpha = float(alpha)

    # Stage B: refit strictly on outer-dev with selected alpha; eval lengths are never inspected.
    dev_len = min(seq.shape[0] for seq in dev_sequences)
    x_dev = _resample_sequences_to_3d(dev_sequences, dev_len)
    x_eval = _resample_sequences_to_3d(eval_sequences, dev_len)

    dev_tf = MultiRocketHydra(random_state=seed + 1)
    f_dev = dev_tf.fit_transform(x_dev)
    f_eval = dev_tf.transform(x_eval)

    dev_scaler = StandardScaler()
    f_dev_s = dev_scaler.fit_transform(f_dev)
    f_eval_s = dev_scaler.transform(f_eval)

    final_clf = RidgeClassifier(alpha=best_alpha, class_weight="balanced")
    final_clf.fit(f_dev_s, dev_labels)
    preds = final_clf.predict(f_eval_s)
    return preds.astype(np.int64), best_alpha
