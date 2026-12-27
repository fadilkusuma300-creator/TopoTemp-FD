"""Leak-free outer leave-one-condition-out and inner group-stratified data splitting.

Outer evaluation protocol:
  - Nine-fold Leave-One-Torque-Speed-Condition-Out (LOCO) over unique (TRQ, SPD) pairs.
  - Each outer fold holds out all records of one operating condition; the other eight
    conditions form the outer development set.

Inner model-selection protocol:
  - Within each outer development set, records are grouped by their configuration
    tuple (TYPE, POS, ZF, TRQ, SPD), keeping repeated-trial IDs strictly together.
  - Groups are partitioned approximately 80:20 into inner-train and inner-validation,
    stratified by POS at the group level so that every POS pair present in the
    development set has at least one group in both inner-train and inner-validation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np

from topotemp_fd.data.dataset import FaultRecord


@dataclass(frozen=True)
class OuterFoldSplit:
    """Index container for one outer leave-one-condition-out fold."""

    fold_idx: int
    held_out_condition: Tuple[float, float]
    dev_indices: List[int]
    held_out_indices: List[int]


@dataclass(frozen=True)
class InnerGroupSplit:
    """Index container for one POS-stratified configuration-group inner split."""

    inner_train_indices: List[int]
    inner_val_indices: List[int]


def iter_outer_loco_folds(records: Sequence[FaultRecord]) -> Iterator[OuterFoldSplit]:
    """Yield outer leave-one-torque-speed-condition-out folds in sorted (TRQ, SPD) order."""
    conditions = sorted({r.meta.condition_key for r in records})
    for fold_idx, cond in enumerate(conditions, start=1):
        dev_indices = [i for i, r in enumerate(records) if r.meta.condition_key != cond]
        held_out_indices = [i for i, r in enumerate(records) if r.meta.condition_key == cond]
        yield OuterFoldSplit(
            fold_idx=fold_idx,
            held_out_condition=cond,
            dev_indices=dev_indices,
            held_out_indices=held_out_indices,
        )


def split_inner_pos_stratified_groups(
    records: Sequence[FaultRecord],
    dev_indices: Sequence[int],
    val_ratio: float = 0.20,
    seed: int = 2026,
) -> InnerGroupSplit:
    """Partition outer-dev records into 80:20 inner-train / inner-val by configuration group.

    Guarantees:
      1. Records sharing (TYPE, POS, ZF, TRQ, SPD) are never split across partitions.
      2. Every POS pair with >= 2 configuration groups in outer-dev appears in both
         inner-train and inner-validation.
    """
    rng = np.random.default_rng(seed)

    # Collect record indices per indivisible configuration group.
    group_to_indices: Dict[Tuple[str, Tuple[str, str], float, float, float], List[int]] = defaultdict(list)
    for idx in dev_indices:
        group_to_indices[records[idx].meta.config_group_key].append(idx)

    # Group configuration keys by POS pair for group-level stratification.
    pos_to_groups: Dict[Tuple[str, str], List[Tuple[str, Tuple[str, str], float, float, float]]] = defaultdict(list)
    for gkey in sorted(group_to_indices.keys()):
        pos_pair = gkey[1]
        pos_to_groups[pos_pair].append(gkey)

    inner_train: List[int] = []
    inner_val: List[int] = []

    for pos_pair in sorted(pos_to_groups.keys()):
        groups = list(pos_to_groups[pos_pair])
        perm = rng.permutation(len(groups))
        shuffled = [groups[i] for i in perm]
        n_groups = len(shuffled)

        if n_groups == 1:
            n_val = 0
        else:
            # Ensure at least 1 group in inner-val and at least 1 group in inner-train.
            n_val = max(1, min(n_groups - 1, int(round(n_groups * val_ratio))))

        val_groups = shuffled[:n_val]
        train_groups = shuffled[n_val:]

        for gkey in val_groups:
            inner_val.extend(group_to_indices[gkey])
        for gkey in train_groups:
            inner_train.extend(group_to_indices[gkey])

    inner_train.sort()
    inner_val.sort()

    # Integrity verification: zero record overlap and zero configuration-group overlap.
    train_groups_set = {records[i].meta.config_group_key for i in inner_train}
    val_groups_set = {records[i].meta.config_group_key for i in inner_val}
    if train_groups_set & val_groups_set:
        raise RuntimeError("Configuration group overlap detected between inner-train and inner-val.")
    if set(inner_train) & set(inner_val):
        raise RuntimeError("Record overlap detected between inner-train and inner-val.")
    if len(inner_train) + len(inner_val) != len(dev_indices):
        raise RuntimeError("Inner split did not preserve all development-set records.")

    return InnerGroupSplit(inner_train_indices=inner_train, inner_val_indices=inner_val)
