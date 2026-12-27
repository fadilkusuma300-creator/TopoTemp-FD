"""Leak-free nine-fold leave-one-condition-out training and out-of-fold evaluation.

Protocol enforced on every outer fold:
  1. Split outer development records by configuration group, stratified by POS.
  2. Fit standardizers, class weights, and candidate sets using inner-train only.
  3. Select epochs or hyperparameters using the task-specific validation criterion.
  4. Refit on the full outer development set and evaluate the held-out condition.
"""

from __future__ import annotations

import copy
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from topotemp_fd.constants import FAULT_CLASSES
from topotemp_fd.data.dataset import (
    ChannelStandardizer,
    FaultRecord,
    WindowedRecord,
    build_windowed_records,
    collate_windowed_records,
    select_channel_indices,
)
from topotemp_fd.data.features import extract_record_feature_matrix
from topotemp_fd.data.splits import (
    iter_outer_loco_folds,
    split_inner_pos_stratified_groups,
)
from topotemp_fd.evaluation.metrics import (
    compute_classification_metrics,
    compute_location_metrics,
)
from topotemp_fd.graph.knowledge_graph import (
    DeviceKnowledgeGraph,
    build_candidate_sets,
    build_device_knowledge_graph,
)
from topotemp_fd.graph.rewiring import rewire_winding_topology
from topotemp_fd.models.baselines import (
    CNN1DClassifier,
    InceptionTimeMember,
    LITEMVClassifier,
    TCNClassifier,
    TemporalTransformerClassifier,
    build_tabular_baseline,
    compute_inverse_frequency_sample_weights,
    expand_param_grid,
    fit_predict_multirocket_hydra,
)
from topotemp_fd.models.joint_model import TopoTempFDModel

JOINT_MODELS = {
    "relation_aware_kg",
    "rewired_kg",
    "two_layer_gcn",
    "attribute_only",
    "attribute_endpoint_id",
}
SEQUENCE_SIX_CLASS_MODELS = {
    "tcn",
    "tcn_no_angle",
    "tcn_no_condition",
    "1d_cnn",
    "inception_time",
    "litemv",
    "temporal_transformer",
}
TABULAR_SIX_CLASS_MODELS = {"decision_tree", "random_forest", "xgboost", "rbf_svm"}


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


class _WindowedRecordDataset(Dataset):
    def __init__(self, items: Sequence[WindowedRecord]) -> None:
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> WindowedRecord:
        return self.items[idx]


def _compute_class_weights_tensor(
    labels: Sequence[int],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    labels_array = np.asarray(labels, dtype=np.int64)
    if labels_array.size == 0:
        raise ValueError("Class weights require at least one training label.")
    counts = np.bincount(labels_array, minlength=num_classes).astype(np.float64)
    total = float(len(labels_array))
    weights = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 0.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _class_weight_metadata(
    labels: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, object]:
    labels_array = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_array, minlength=len(class_names)).astype(np.int64)
    total = float(len(labels_array))
    weights = np.where(
        counts > 0,
        total / (len(class_names) * np.maximum(counts, 1)),
        0.0,
    )
    return {
        "counts": {name: int(counts[i]) for i, name in enumerate(class_names)},
        "weights": {name: float(weights[i]) for i, name in enumerate(class_names)},
    }


def _weighted_probability_nll(
    probabilities: np.ndarray,
    targets: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int,
) -> float:
    """Evaluate inverse-frequency-weighted multiclass NLL using training supports."""
    targets = np.asarray(targets, dtype=np.int64)
    train_labels = np.asarray(train_labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape != (len(targets), num_classes):
        raise ValueError("Probability matrix shape does not match validation labels and classes.")
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every validation class must be represented in the training partition.")
    if np.any(targets < 0) or np.any(targets >= num_classes):
        raise ValueError("Validation labels fall outside the training-supported class set.")
    class_weights = len(train_labels) / (num_classes * counts)
    sample_weights = class_weights[targets]
    chosen = np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0)
    return float(-np.sum(sample_weights * np.log(chosen)) / np.sum(sample_weights))


def _evaluate_joint_validation_nll(
    model: TopoTempFDModel,
    val_loader: DataLoader,
    candidate_sets: Dict[str, List[Tuple[str, str]]],
    class_weights: torch.Tensor,
    device: torch.device,
) -> float:
    """Compute validation joint NLL with weights fixed from inner-train."""
    model.eval()
    weighted_loss_sum = 0.0
    weight_sum = 0.0
    with torch.no_grad():
        for batch in val_loader:
            targets = batch["class_targets"].to(device)
            total_loss, _, _, _ = model.compute_joint_loss(
                windows=batch["windows"].to(device),
                sample_mask=batch["sample_mask"].to(device),
                window_mask=batch["window_mask"].to(device),
                class_targets=targets,
                pos_pairs=batch["pos_pairs"],
                candidate_sets=candidate_sets,
                class_weights=class_weights,
            )
            batch_weights = class_weights[targets]
            batch_weight_sum = float(batch_weights.sum().item())
            weighted_loss_sum += float(total_loss.item()) * batch_weight_sum
            weight_sum += batch_weight_sum
    if weight_sum <= 0.0:
        raise ValueError("Validation joint NLL has no positive class-weight support.")
    return weighted_loss_sum / weight_sum


def _train_joint_model_fold(
    train_items: Sequence[WindowedRecord],
    val_items: Optional[Sequence[WindowedRecord]],
    candidate_sets: Dict[str, List[Tuple[str, str]]],
    kg: DeviceKnowledgeGraph,
    structure_mode: str,
    cfg: Dict[str, object],
    device: torch.device,
    seed: int,
    fixed_epochs: Optional[int] = None,
) -> Tuple[TopoTempFDModel, int]:
    """Train the joint model and select its epoch by class-balanced validation NLL."""
    set_global_seed(seed)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    pair_dims = model_cfg.get("pair_mlp_dims", [192, 128, 64])
    score_dims = model_cfg.get("score_mlp_dims", [640, 256, 128, 1])

    model = TopoTempFDModel(
        kg=kg,
        structure_mode=structure_mode,
        in_channels=train_items[0].windows.shape[1],
        tcn_channels=int(model_cfg["tcn_channels"]),
        tcn_kernel_size=int(model_cfg["tcn_kernel_size"]),
        tcn_dilations=tuple(model_cfg["tcn_dilations"]),
        tcn_dropout=float(model_cfg["tcn_dropout"]),
        graph_dim=int(cfg["graph"]["hidden_dim"]),
        pair_hidden_dim=int(pair_dims[1]),
        pair_dropout=float(model_cfg["pair_mlp_dropout"]),
        score_hidden_dims=(int(score_dims[1]), int(score_dims[2])),
        score_dropout=float(model_cfg["score_mlp_dropout"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    batch_size = int(train_cfg["batch_size"])
    max_epochs = int(fixed_epochs if fixed_epochs is not None else train_cfg["max_epochs"])
    patience = int(train_cfg["early_stopping_patience"])

    class_weights = _compute_class_weights_tensor(
        [item.fault_class_idx for item in train_items],
        num_classes=len(FAULT_CLASSES),
        device=device,
    )
    if torch.any(class_weights <= 0):
        raise ValueError("All six fault classes must be represented in the joint training partition.")

    train_loader = DataLoader(
        _WindowedRecordDataset(train_items),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_windowed_records,
    )
    val_loader = (
        DataLoader(
            _WindowedRecordDataset(val_items),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_windowed_records,
        )
        if val_items is not None
        else None
    )

    best_score = float("inf")
    best_epoch = max_epochs
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss, _, _, _ = model.compute_joint_loss(
                windows=batch["windows"].to(device),
                sample_mask=batch["sample_mask"].to(device),
                window_mask=batch["window_mask"].to(device),
                class_targets=batch["class_targets"].to(device),
                pos_pairs=batch["pos_pairs"],
                candidate_sets=candidate_sets,
                class_weights=class_weights,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if val_loader is not None:
            val_nll = _evaluate_joint_validation_nll(
                model=model,
                val_loader=val_loader,
                candidate_sets=candidate_sets,
                class_weights=class_weights,
                device=device,
            )
            if val_nll < best_score:
                best_score = val_nll
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

    if val_loader is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def _instantiate_sequence_classifier(
    model_name: str,
    in_channels: int,
    num_classes: int,
    cfg: Dict[str, object],
) -> torch.nn.Module:
    model_cfg = cfg["model"]
    if model_name in ("tcn", "tcn_no_angle", "tcn_no_condition", "tcn_44"):
        return TCNClassifier(
            num_classes=num_classes,
            in_channels=in_channels,
            hidden_channels=int(model_cfg["tcn_channels"]),
            kernel_size=int(model_cfg["tcn_kernel_size"]),
            dilations=tuple(model_cfg["tcn_dilations"]),
            dropout=float(model_cfg["tcn_dropout"]),
        )
    if model_name == "1d_cnn":
        return CNN1DClassifier(num_classes=num_classes, in_channels=in_channels, channels=64, kernel_size=5, dropout=0.3)
    if model_name == "inception_time":
        return InceptionTimeMember(num_classes=num_classes, in_channels=in_channels, depth=6, nb_filters=32, kernel_sizes=(10, 20, 40), dropout=0.2)
    if model_name == "litemv":
        return LITEMVClassifier(num_classes=num_classes, in_channels=in_channels, nb_filters=32, dropout=0.2)
    if model_name == "temporal_transformer":
        return TemporalTransformerClassifier(
            num_classes=num_classes,
            in_channels=in_channels,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
        )
    raise ValueError(f"Unsupported sequence baseline: '{model_name}'.")


def _train_sequence_classifier(
    model_name: str,
    train_items: Sequence[WindowedRecord],
    val_items: Optional[Sequence[WindowedRecord]],
    num_classes: int,
    target_field: str,
    cfg: Dict[str, object],
    device: torch.device,
    seed: int,
    fixed_epochs: Optional[int] = None,
) -> Tuple[torch.nn.Module, int]:
    """Train a sequence classifier with task-balanced validation-loss selection."""
    set_global_seed(seed)
    train_cfg = cfg["training"]
    model = _instantiate_sequence_classifier(
        model_name=model_name,
        in_channels=train_items[0].windows.shape[1],
        num_classes=num_classes,
        cfg=cfg,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    batch_size = int(train_cfg["batch_size"])
    max_epochs = int(fixed_epochs if fixed_epochs is not None else train_cfg["max_epochs"])
    patience = int(train_cfg["early_stopping_patience"])

    target_key = "pos_targets" if target_field == "pos" else "class_targets"
    train_labels = [
        item.pos_idx if target_field == "pos" else item.fault_class_idx for item in train_items
    ]
    class_weights = _compute_class_weights_tensor(train_labels, num_classes=num_classes, device=device)
    if torch.any(class_weights <= 0):
        raise ValueError("Every output class must be represented in the training partition.")

    train_loader = DataLoader(
        _WindowedRecordDataset(train_items),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_windowed_records,
    )
    val_loader = (
        DataLoader(
            _WindowedRecordDataset(val_items),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_windowed_records,
        )
        if val_items is not None
        else None
    )

    best_score = float("inf")
    best_epoch = max_epochs
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                batch["windows"].to(device),
                batch["sample_mask"].to(device),
                batch["window_mask"].to(device),
            )
            loss = F.cross_entropy(logits, batch[target_key].to(device), weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if val_loader is not None:
            model.eval()
            weighted_loss_sum = 0.0
            weight_sum = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    targets = batch[target_key].to(device)
                    logits = model(
                        batch["windows"].to(device),
                        batch["sample_mask"].to(device),
                        batch["window_mask"].to(device),
                    )
                    weighted_loss_sum += float(
                        F.cross_entropy(
                            logits, targets, weight=class_weights, reduction="sum"
                        ).item()
                    )
                    weight_sum += float(class_weights[targets].sum().item())
            if weight_sum <= 0.0:
                raise ValueError("Validation loss has no positive training-derived class-weight support.")
            val_loss = weighted_loss_sum / weight_sum
            if val_loss < best_score:
                best_score = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if val_loader is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def run_loco_evaluation(
    records: Sequence[FaultRecord],
    model_name: str,
    cfg: Dict[str, object],
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """Execute nine-fold leave-one-condition-out evaluation for any supported model."""
    run_seed = int(seed if seed is not None else cfg["training"]["seed"])
    device = resolve_device(str(cfg["training"].get("device", "auto")))
    win_size = int(cfg["data"]["window_size"])
    win_stride = int(cfg["data"]["window_stride"])
    val_ratio = float(cfg["data"]["inner_val_ratio"])
    std_angle = bool(cfg["data"].get("standardize_angle_components", False))

    base_kg = build_device_knowledge_graph()
    if model_name == "rewired_kg":
        kg, _ = rewire_winding_topology(
            base_kg,
            seed=int(cfg["graph"]["rewiring_seed"]),
            swaps_per_edge=int(cfg["graph"]["rewiring_swaps_per_edge"]),
            max_proposals_per_edge=int(cfg["graph"]["rewiring_max_proposals_per_edge"]),
        )
    else:
        kg = base_kg

    drop_angle = model_name == "tcn_no_angle"
    drop_condition = model_name == "tcn_no_condition"
    ch_indices = select_channel_indices(drop_angle=drop_angle, drop_condition=drop_condition)

    oof_records: List[Dict[str, object]] = []
    fold_metadata: List[Dict[str, object]] = []
    outer_folds = list(iter_outer_loco_folds(records))

    # Precompute 52-D tabular matrix only if required (all features are strictly record-internal).
    tabular_x = (
        extract_record_feature_matrix(records)
        if model_name in TABULAR_SIX_CLASS_MODELS or model_name == "xgboost_44"
        else None
    )

    for fold in outer_folds:
        fold_seed = run_seed + fold.fold_idx * 100
        split_seed = int(cfg["training"].get("split_seed", cfg["training"]["seed"])) + fold.fold_idx * 100
        inner_split = split_inner_pos_stratified_groups(
            records=records,
            dev_indices=fold.dev_indices,
            val_ratio=val_ratio,
            seed=split_seed,
        )
        inner_train_recs = [records[i] for i in inner_split.inner_train_indices]
        inner_val_recs = [records[i] for i in inner_split.inner_val_indices]
        dev_recs = [records[i] for i in fold.dev_indices]
        held_recs = [records[i] for i in fold.held_out_indices]
        fold_info: Dict[str, object] = {
            "fold": int(fold.fold_idx),
            "held_out_condition": [float(fold.held_out_condition[0]), float(fold.held_out_condition[1])],
            "n_inner_train": int(len(inner_train_recs)),
            "n_inner_validation": int(len(inner_val_recs)),
            "n_outer_development": int(len(dev_recs)),
            "n_held_out": int(len(held_recs)),
            "base_initialization_seed": int(run_seed),
            "split_seed": int(split_seed),
            "selection_seed": int(fold_seed),
            "refit_seed": int(fold_seed),
        }
        inner_train_pos = {r.meta.pos_pair for r in inner_train_recs}
        inner_val_pos = {r.meta.pos_pair for r in inner_val_recs}
        dev_candidate_sets = build_candidate_sets(
            [r.meta.fault_class for r in dev_recs],
            [r.meta.pos_pair for r in dev_recs],
        )
        dev_supported_pos = {pair for pairs in dev_candidate_sets.values() for pair in pairs}
        held_pos = {r.meta.pos_pair for r in held_recs}
        held_pos_covered = held_pos & dev_supported_pos
        coverage = len(held_pos_covered) / len(held_pos) if held_pos else 0.0
        if (
            len(inner_train_pos) != 44
            or len(inner_val_pos) != 44
            or len(dev_supported_pos) != 44
            or coverage != 1.0
        ):
            raise ValueError(
                "The fixed Bench C split must retain all 44 POS pairs in inner-train, "
                "inner-validation, and outer-development candidate sets, with full held-out coverage."
            )
        fold_info.update(
            {
                "inner_train_pos_count": len(inner_train_pos),
                "inner_validation_pos_count": len(inner_val_pos),
                "outer_development_candidate_count": len(dev_supported_pos),
                "held_out_pos_count": len(held_pos),
                "held_out_pos_candidate_coverage": float(coverage),
            }
        )

        # ------------------------------------------------------------------
        # 1. Joint hierarchical classification + location models
        # ------------------------------------------------------------------
        if model_name in JOINT_MODELS:
            # Stage A: inner-train fit & inner-val epoch selection.
            inner_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(inner_train_recs)
            inner_cands = build_candidate_sets(
                [r.meta.fault_class for r in inner_train_recs],
                [r.meta.pos_pair for r in inner_train_recs],
            )
            inner_tr_win = build_windowed_records(inner_train_recs, inner_std, win_size, win_stride, ch_indices)
            inner_va_win = build_windowed_records(inner_val_recs, inner_std, win_size, win_stride, ch_indices)

            if sum(len(v) for v in inner_cands.values()) != 44 or any(not v for v in inner_cands.values()):
                raise ValueError("The inner-train candidate sets must support all 44 observed POS pairs.")
            _, best_epoch = _train_joint_model_fold(
                train_items=inner_tr_win,
                val_items=inner_va_win,
                candidate_sets=inner_cands,
                kg=kg,
                structure_mode=model_name,
                cfg=cfg,
                device=device,
                seed=fold_seed,
            )

            # Stage B: refit strictly on full outer-dev and evaluate on held-out condition.
            dev_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(dev_recs)
            dev_cands = dev_candidate_sets
            dev_win = build_windowed_records(dev_recs, dev_std, win_size, win_stride, ch_indices)
            held_win = build_windowed_records(held_recs, dev_std, win_size, win_stride, ch_indices)

            if sum(len(v) for v in dev_cands.values()) != 44 or any(not v for v in dev_cands.values()):
                raise ValueError("The outer-development candidate sets must support all 44 observed POS pairs.")
            final_model, _ = _train_joint_model_fold(
                train_items=dev_win,
                val_items=None,
                candidate_sets=dev_cands,
                kg=kg,
                structure_mode=model_name,
                cfg=cfg,
                device=device,
                seed=fold_seed + 1,
                fixed_epochs=best_epoch,
            )
            fold_info.update(
                {
                    "selection_criterion": "inner-validation class-balanced joint negative log-likelihood",
                    "selected_epoch": int(best_epoch),
                    "refit_seed": int(fold_seed + 1),
                    "class_weights": {
                        "inner_train": _class_weight_metadata(
                            [item.fault_class_idx for item in inner_tr_win], FAULT_CLASSES
                        ),
                        "outer_development": _class_weight_metadata(
                            [item.fault_class_idx for item in dev_win], FAULT_CLASSES
                        ),
                    },
                    "candidate_counts_inner_train": {k: len(v) for k, v in inner_cands.items()},
                    "candidate_counts_outer_development": {k: len(v) for k, v in dev_cands.items()},
                }
            )
            final_model.eval()

            held_loader = DataLoader(
                _WindowedRecordDataset(held_win),
                batch_size=int(cfg["training"]["batch_size"]),
                shuffle=False,
                collate_fn=collate_windowed_records,
            )
            cursor = 0
            for batch in held_loader:
                out = final_model.predict_batch(
                    windows=batch["windows"].to(device),
                    sample_mask=batch["sample_mask"].to(device),
                    window_mask=batch["window_mask"].to(device),
                    candidate_sets=dev_cands,
                    true_class_targets=batch["class_targets"].to(device),
                )
                bsz = len(batch["record_indices"])
                for k in range(bsz):
                    rec = held_recs[cursor + k]
                    oof_records.append(
                        {
                            "record_idx": rec.record_idx,
                            "fold": fold.fold_idx,
                            "torque": rec.meta.torque,
                            "speed": rec.meta.speed,
                            "zf": rec.meta.zf,
                            "true_class_idx": rec.meta.fault_class_idx,
                            "true_class": rec.meta.fault_class,
                            "pred_class_idx": int(out["pred_class_indices"][k]),
                            "pred_class": FAULT_CLASSES[int(out["pred_class_indices"][k])],
                            "true_pos": list(rec.meta.pos_pair),
                            "pred_pos_e2e": list(out["e2e_pred_pairs"][k]),
                            "pred_pos_oracle": list(out["oracle_pred_pairs"][k]),
                        }
                    )
                cursor += bsz

        # ------------------------------------------------------------------
        # 2. Direct 44-class location classifiers (TCN-44, XGBoost-44)
        # ------------------------------------------------------------------
        elif model_name in ("tcn_44", "xgboost_44"):
            dev_pos_list = sorted({r.meta.pos_pair for r in dev_recs})
            if len(dev_pos_list) != 44:
                raise ValueError(f"The outer-development set must support 44 POS pairs, found {len(dev_pos_list)}.")
            pos_to_idx = {p: i for i, p in enumerate(dev_pos_list)}
            pos_to_cls: Dict[Tuple[str, str], str] = {}
            for r in dev_recs:
                pos_to_cls[r.meta.pos_pair] = r.meta.fault_class
            dev_cands = dev_candidate_sets
            if sum(len(v) for v in dev_cands.values()) != 44 or any(not v for v in dev_cands.values()):
                raise ValueError("The outer-development candidate sets must support all 44 observed POS pairs.")
            if any(r.meta.pos_pair not in pos_to_idx for r in held_recs):
                raise ValueError("A held-out POS pair is absent from the outer-development candidate set.")

            if model_name == "tcn_44":
                inner_pos_list = sorted({r.meta.pos_pair for r in inner_train_recs})
                if len(inner_pos_list) != 44:
                    raise ValueError(f"The inner-train set must support 44 POS pairs, found {len(inner_pos_list)}.")
                inner_pos_to_idx = {p: i for i, p in enumerate(inner_pos_list)}
                inner_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(inner_train_recs)
                inner_tr_win = build_windowed_records(
                    inner_train_recs, inner_std, win_size, win_stride, ch_indices, inner_pos_to_idx
                )
                inner_va_win = build_windowed_records(
                    inner_val_recs, inner_std, win_size, win_stride, ch_indices, inner_pos_to_idx
                )
                _, best_epoch = _train_sequence_classifier(
                    model_name="tcn_44",
                    train_items=inner_tr_win,
                    val_items=inner_va_win,
                    num_classes=len(inner_pos_list),
                    target_field="pos",
                    cfg=cfg,
                    device=device,
                    seed=fold_seed,
                )

                dev_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(dev_recs)
                dev_win = build_windowed_records(dev_recs, dev_std, win_size, win_stride, ch_indices, pos_to_idx)
                held_win = build_windowed_records(held_recs, dev_std, win_size, win_stride, ch_indices, pos_to_idx)
                fold_info.update(
                    {
                        "selection_criterion": "inner-validation POS-balanced cross-entropy",
                        "selected_epoch": int(best_epoch),
                        "refit_seed": int(fold_seed + 1),
                        "class_weights": {
                            "inner_train": _class_weight_metadata(
                                [item.pos_idx for item in inner_tr_win],
                                [f"{a}_{b}" for a, b in inner_pos_list],
                            ),
                            "outer_development": _class_weight_metadata(
                                [item.pos_idx for item in dev_win],
                                [f"{a}_{b}" for a, b in dev_pos_list],
                            ),
                        },
                    }
                )
                final_model, _ = _train_sequence_classifier(
                    model_name="tcn_44",
                    train_items=dev_win,
                    val_items=None,
                    num_classes=len(dev_pos_list),
                    target_field="pos",
                    cfg=cfg,
                    device=device,
                    seed=fold_seed + 1,
                    fixed_epochs=best_epoch,
                )
                final_model.eval()
                held_loader = DataLoader(
                    _WindowedRecordDataset(held_win),
                    batch_size=int(cfg["training"]["batch_size"]),
                    shuffle=False,
                    collate_fn=collate_windowed_records,
                )
                all_probs: List[np.ndarray] = []
                with torch.no_grad():
                    for batch in held_loader:
                        logits = final_model(
                            batch["windows"].to(device),
                            batch["sample_mask"].to(device),
                            batch["window_mask"].to(device),
                        )
                        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
                probs = np.concatenate(all_probs, axis=0)
            else:
                assert tabular_x is not None
                inner_pos_list = sorted({r.meta.pos_pair for r in inner_train_recs})
                if len(inner_pos_list) != 44:
                    raise ValueError(f"The inner-train set must support 44 POS pairs, found {len(inner_pos_list)}.")
                inner_pos_to_idx = {p: i for i, p in enumerate(inner_pos_list)}
                y_itr = np.array([inner_pos_to_idx[r.meta.pos_pair] for r in inner_train_recs], dtype=np.int64)
                y_iva = np.array([inner_pos_to_idx[r.meta.pos_pair] for r in inner_val_recs], dtype=np.int64)
                x_itr = tabular_x[inner_split.inner_train_indices]
                x_iva = tabular_x[inner_split.inner_val_indices]
                sw_itr = compute_inverse_frequency_sample_weights(y_itr)

                # Stage A: select hyperparameters by POS-balanced validation cross-entropy.
                best_params: Dict[str, object] = {}
                best_val_nll = float("inf")
                for cand_params in expand_param_grid("xgboost_44"):
                    clf_cand = build_tabular_baseline(
                        "xgboost_44",
                        num_classes=len(inner_pos_list),
                        seed=fold_seed,
                        params=cand_params,
                    )
                    clf_cand.fit(x_itr, y_itr, sample_weight=sw_itr)
                    val_probs = clf_cand.predict_proba(x_iva)
                    val_nll = _weighted_probability_nll(
                        val_probs, y_iva, y_itr, num_classes=len(inner_pos_list)
                    )
                    if val_nll < best_val_nll:
                        best_val_nll = val_nll
                        best_params = cand_params

                fold_info.update(
                    {
                        "selection_criterion": "inner-validation POS-balanced cross-entropy",
                        "refit_seed": int(fold_seed + 1),
                        "selected_hyperparameters": best_params,
                        "best_validation_loss": float(best_val_nll),
                        "class_weights": {
                            "inner_train": _class_weight_metadata(
                                y_itr, [f"{a}_{b}" for a, b in inner_pos_list]
                            ),
                        },
                    }
                )

                # Stage B: refit strictly on full outer-dev with selected hyperparameters.
                y_dev = np.array([pos_to_idx[r.meta.pos_pair] for r in dev_recs], dtype=np.int64)
                sample_w = compute_inverse_frequency_sample_weights(y_dev)
                fold_info.setdefault("class_weights", {})["outer_development"] = _class_weight_metadata(
                    y_dev, [f"{a}_{b}" for a, b in dev_pos_list]
                )
                clf = build_tabular_baseline(
                    "xgboost_44",
                    num_classes=len(dev_pos_list),
                    seed=fold_seed + 1,
                    params=best_params,
                )
                clf.fit(tabular_x[fold.dev_indices], y_dev, sample_weight=sample_w)
                probs = clf.predict_proba(tabular_x[fold.held_out_indices])

            for k, rec in enumerate(held_recs):
                p_vec = probs[k]
                best_unrestricted = dev_pos_list[int(np.argmax(p_vec))]
                inferred_cls = pos_to_cls[best_unrestricted]
                inferred_cls_idx = FAULT_CLASSES.index(inferred_cls)

                # Oracle evaluation: re-rank the 44-class probabilities within the true fault class.
                true_cands = dev_cands[rec.meta.fault_class]
                cand_indices = [pos_to_idx[p] for p in true_cands]
                best_oracle = true_cands[int(np.argmax(p_vec[cand_indices]))]

                oof_records.append(
                    {
                        "record_idx": rec.record_idx,
                        "fold": fold.fold_idx,
                        "torque": rec.meta.torque,
                        "speed": rec.meta.speed,
                        "zf": rec.meta.zf,
                        "true_class_idx": rec.meta.fault_class_idx,
                        "true_class": rec.meta.fault_class,
                        "pred_class_idx": inferred_cls_idx,
                        "pred_class": inferred_cls,
                        "true_pos": list(rec.meta.pos_pair),
                        "pred_pos_e2e": list(best_unrestricted),
                        "pred_pos_oracle": list(best_oracle),
                    }
                )

        # ------------------------------------------------------------------
        # 3. Six-class neural sequence baselines
        # ------------------------------------------------------------------
        elif model_name in SEQUENCE_SIX_CLASS_MODELS:
            n_members = 5 if model_name == "inception_time" else 1
            inner_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(inner_train_recs)
            inner_tr_win = build_windowed_records(inner_train_recs, inner_std, win_size, win_stride, ch_indices)
            inner_va_win = build_windowed_records(inner_val_recs, inner_std, win_size, win_stride, ch_indices)

            dev_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(dev_recs)
            dev_win = build_windowed_records(dev_recs, dev_std, win_size, win_stride, ch_indices)
            held_win = build_windowed_records(held_recs, dev_std, win_size, win_stride, ch_indices)
            held_loader = DataLoader(
                _WindowedRecordDataset(held_win),
                batch_size=int(cfg["training"]["batch_size"]),
                shuffle=False,
                collate_fn=collate_windowed_records,
            )

            member_probs: List[np.ndarray] = []
            selected_epochs: List[int] = []
            for m_idx in range(n_members):
                _, best_epoch = _train_sequence_classifier(
                    model_name=model_name,
                    train_items=inner_tr_win,
                    val_items=inner_va_win,
                    num_classes=len(FAULT_CLASSES),
                    target_field="class",
                    cfg=cfg,
                    device=device,
                    seed=fold_seed + m_idx * 17,
                )
                selected_epochs.append(int(best_epoch))
                model_m, _ = _train_sequence_classifier(
                    model_name=model_name,
                    train_items=dev_win,
                    val_items=None,
                    num_classes=len(FAULT_CLASSES),
                    target_field="class",
                    cfg=cfg,
                    device=device,
                    seed=fold_seed + m_idx * 17 + 1,
                    fixed_epochs=best_epoch,
                )
                model_m.eval()
                chunks: List[np.ndarray] = []
                with torch.no_grad():
                    for batch in held_loader:
                        logits = model_m(
                            batch["windows"].to(device),
                            batch["sample_mask"].to(device),
                            batch["window_mask"].to(device),
                        )
                        chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
                member_probs.append(np.concatenate(chunks, axis=0))

            avg_probs = np.mean(member_probs, axis=0)
            preds = np.argmax(avg_probs, axis=1)
            fold_info.update(
                {
                    "selection_criterion": "inner-validation class-balanced cross-entropy",
                    "selected_epochs": selected_epochs,
                    "refit_seed": int(fold_seed + 1),
                    "class_weights": {
                        "inner_train": _class_weight_metadata(
                            [r.meta.fault_class_idx for r in inner_train_recs], FAULT_CLASSES
                        ),
                        "outer_development": _class_weight_metadata(
                            [r.meta.fault_class_idx for r in dev_recs], FAULT_CLASSES
                        ),
                    },
                }
            )
            for k, rec in enumerate(held_recs):
                oof_records.append(
                    {
                        "record_idx": rec.record_idx,
                        "fold": fold.fold_idx,
                        "torque": rec.meta.torque,
                        "speed": rec.meta.speed,
                        "zf": rec.meta.zf,
                        "true_class_idx": rec.meta.fault_class_idx,
                        "true_class": rec.meta.fault_class,
                        "pred_class_idx": int(preds[k]),
                        "pred_class": FAULT_CLASSES[int(preds[k])],
                    }
                )

        # ------------------------------------------------------------------
        # 4. Six-class tabular and MultiRocket-Hydra baselines
        # ------------------------------------------------------------------
        elif model_name in TABULAR_SIX_CLASS_MODELS:
            assert tabular_x is not None
            x_itr = tabular_x[inner_split.inner_train_indices]
            x_iva = tabular_x[inner_split.inner_val_indices]
            y_itr = np.array([r.meta.fault_class_idx for r in inner_train_recs], dtype=np.int64)
            y_iva = np.array([r.meta.fault_class_idx for r in inner_val_recs], dtype=np.int64)
            six_labels = list(range(len(FAULT_CLASSES)))

            # Stage A: inner-validation Macro-F1 hyperparameter selection.
            best_params = {}
            best_f1 = -1.0
            if model_name == "xgboost":
                uniq_itr = sorted(set(y_itr.tolist()))
                g2l_itr = {g: l for l, g in enumerate(uniq_itr)}
                l2g_itr = np.asarray(uniq_itr, dtype=np.int64)
                y_itr_local = np.array([g2l_itr[int(v)] for v in y_itr], dtype=np.int64)
                sw_itr = compute_inverse_frequency_sample_weights(y_itr_local)
                for cand_params in expand_param_grid(model_name):
                    clf_cand = build_tabular_baseline(
                        model_name, num_classes=len(uniq_itr), seed=fold_seed, params=cand_params
                    )
                    clf_cand.fit(x_itr, y_itr_local, sample_weight=sw_itr)
                    vp = l2g_itr[clf_cand.predict(x_iva).astype(np.int64)]
                    sc = float(f1_score(y_iva, vp, labels=six_labels, average="macro", zero_division=0))
                    if sc > best_f1:
                        best_f1 = sc
                        best_params = cand_params
            else:
                for cand_params in expand_param_grid(model_name):
                    clf_cand = build_tabular_baseline(
                        model_name, num_classes=len(FAULT_CLASSES), seed=fold_seed, params=cand_params
                    )
                    clf_cand.fit(x_itr, y_itr)
                    vp = clf_cand.predict(x_iva)
                    sc = float(f1_score(y_iva, vp, labels=six_labels, average="macro", zero_division=0))
                    if sc > best_f1:
                        best_f1 = sc
                        best_params = cand_params

            fold_info.update(
                {
                    "selection_criterion": "inner-validation Macro-F1",
                    "selected_hyperparameters": best_params,
                    "refit_seed": int(fold_seed + 1),
                }
            )
            # Stage B: refit strictly on full outer-dev with selected hyperparameters.
            y_dev = np.array([r.meta.fault_class_idx for r in dev_recs], dtype=np.int64)
            if model_name == "xgboost":
                uniq_dev = sorted(set(y_dev.tolist()))
                g2l_dev = {g: l for l, g in enumerate(uniq_dev)}
                l2g_dev = np.asarray(uniq_dev, dtype=np.int64)
                y_dev_local = np.array([g2l_dev[int(v)] for v in y_dev], dtype=np.int64)
                sw_dev = compute_inverse_frequency_sample_weights(y_dev_local)
                fold_info["class_weights"] = {
                    "inner_train": _class_weight_metadata(
                        y_itr_local, [FAULT_CLASSES[i] for i in uniq_itr]
                    ),
                    "outer_development": _class_weight_metadata(
                        y_dev_local, [FAULT_CLASSES[i] for i in uniq_dev]
                    ),
                }
                clf = build_tabular_baseline(
                    model_name, num_classes=len(uniq_dev), seed=fold_seed + 1, params=best_params
                )
                clf.fit(tabular_x[fold.dev_indices], y_dev_local, sample_weight=sw_dev)
                preds = l2g_dev[clf.predict(tabular_x[fold.held_out_indices]).astype(np.int64)]
            else:
                clf = build_tabular_baseline(
                    model_name, num_classes=len(FAULT_CLASSES), seed=fold_seed + 1, params=best_params
                )
                clf.fit(tabular_x[fold.dev_indices], y_dev)
                preds = clf.predict(tabular_x[fold.held_out_indices])
            for k, rec in enumerate(held_recs):
                oof_records.append(
                    {
                        "record_idx": rec.record_idx,
                        "fold": fold.fold_idx,
                        "torque": rec.meta.torque,
                        "speed": rec.meta.speed,
                        "zf": rec.meta.zf,
                        "true_class_idx": rec.meta.fault_class_idx,
                        "true_class": rec.meta.fault_class,
                        "pred_class_idx": int(preds[k]),
                        "pred_class": FAULT_CLASSES[int(preds[k])],
                    }
                )

        elif model_name == "multirocket_hydra":
            inner_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(inner_train_recs)
            itr_seqs = [inner_std.transform_array(r.signals) for r in inner_train_recs]
            iva_seqs = [inner_std.transform_array(r.signals) for r in inner_val_recs]
            y_itr = np.array([r.meta.fault_class_idx for r in inner_train_recs], dtype=np.int64)
            y_iva = np.array([r.meta.fault_class_idx for r in inner_val_recs], dtype=np.int64)

            dev_std = ChannelStandardizer(standardize_angle_components=std_angle).fit(dev_recs)
            dev_seqs = [dev_std.transform_array(r.signals) for r in dev_recs]
            ev_seqs = [dev_std.transform_array(r.signals) for r in held_recs]
            y_dev = np.array([r.meta.fault_class_idx for r in dev_recs], dtype=np.int64)

            preds, selected_alpha = fit_predict_multirocket_hydra(
                inner_train_sequences=itr_seqs,
                inner_train_labels=y_itr,
                inner_val_sequences=iva_seqs,
                inner_val_labels=y_iva,
                dev_sequences=dev_seqs,
                dev_labels=y_dev,
                eval_sequences=ev_seqs,
                num_classes=len(FAULT_CLASSES),
                seed=fold_seed,
            )
            fold_info.update(
                {
                    "selection_criterion": "inner-validation Macro-F1",
                    "selected_alpha": float(selected_alpha),
                    "refit_seed": int(fold_seed + 1),
                }
            )
            for k, rec in enumerate(held_recs):
                oof_records.append(
                    {
                        "record_idx": rec.record_idx,
                        "fold": fold.fold_idx,
                        "torque": rec.meta.torque,
                        "speed": rec.meta.speed,
                        "zf": rec.meta.zf,
                        "true_class_idx": rec.meta.fault_class_idx,
                        "true_class": rec.meta.fault_class,
                        "pred_class_idx": int(preds[k]),
                        "pred_class": FAULT_CLASSES[int(preds[k])],
                    }
                )
        else:
            raise ValueError(f"Unsupported model_name: '{model_name}'.")

        fold_metadata.append(fold_info)

    # Preserve one aligned out-of-fold prediction for every input record.
    oof_records.sort(key=lambda r: int(r["record_idx"]))
    record_indices = [int(r["record_idx"]) for r in oof_records]
    if len(record_indices) != len(records) or len(set(record_indices)) != len(records):
        raise RuntimeError("Out-of-fold predictions do not contain exactly one row per input record.")

    y_true = [int(r["true_class_idx"]) for r in oof_records]
    y_pred = [int(r["pred_class_idx"]) for r in oof_records]
    summary: Dict[str, object] = {
        "model": model_name,
        "seed": run_seed,
        "classification": compute_classification_metrics(y_true, y_pred),
    }
    if "pred_pos_e2e" in oof_records[0]:
        summary["location"] = compute_location_metrics(
            true_classes=y_true,
            pred_classes=y_pred,
            true_pos_pairs=[tuple(r["true_pos"]) for r in oof_records],
            pred_e2e_pairs=[tuple(r["pred_pos_e2e"]) for r in oof_records],
            pred_oracle_pairs=[tuple(r["pred_pos_oracle"]) for r in oof_records],
        )

    return {"summary": summary, "fold_metadata": fold_metadata, "predictions": oof_records}
