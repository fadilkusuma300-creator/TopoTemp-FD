"""Bench C data loading, windowing, statistical feature extraction, and LOCO splitting."""

from topotemp_fd.data.dataset import (
    ChannelStandardizer,
    FaultRecord,
    WindowedRecord,
    load_bench_c_records,
    parse_bench_c_filename,
    window_record,
)
from topotemp_fd.data.features import extract_record_feature_matrix, extract_record_features_52d
from topotemp_fd.data.splits import (
    InnerGroupSplit,
    OuterFoldSplit,
    iter_outer_loco_folds,
    split_inner_pos_stratified_groups,
)

__all__ = [
    "ChannelStandardizer",
    "FaultRecord",
    "InnerGroupSplit",
    "OuterFoldSplit",
    "WindowedRecord",
    "extract_record_feature_matrix",
    "extract_record_features_52d",
    "iter_outer_loco_folds",
    "load_bench_c_records",
    "parse_bench_c_filename",
    "split_inner_pos_stratified_groups",
    "window_record",
]
