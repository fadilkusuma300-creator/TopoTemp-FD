"""Residual Temporal Convolutional Network (TCN) and hierarchical masked pooling.

Implements a three-block causal dilated residual TCN (Bai et al., 2018) with
hidden dimension 64, kernel size 5, and dilations (1, 2, 4). Overlapping windows
are aggregated via masked mean and max pooling at both the window level (128-D)
and the record level (256-D), strictly excluding zero-padded tail samples.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    """Trim trailing padding positions to maintain strict causal receptive fields."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TCNResidualBlock(nn.Module):
    """Two-layer causal dilated 1D convolutional residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(dropout)

        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.out_act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.bn1(self.chomp1(self.conv1(x)))))
        h = self.drop2(self.act2(self.bn2(self.chomp2(self.conv2(h)))))
        return self.out_act(h + self.shortcut(x))


def masked_mean_max_pool_1d(
    features: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute concatenated masked mean and max pooling over the final sequence axis.

    Args:
        features: Tensor of shape [N, D, L].
        valid_mask: Boolean mask of shape [N, L], True on valid original samples.

    Returns:
        Pooled representation of shape [N, 2 * D].
    """
    mask_f = valid_mask.unsqueeze(1).to(dtype=features.dtype)  # [N, 1, L]
    lengths = mask_f.sum(dim=-1).clamp(min=1.0)  # [N, 1]
    mean_pool = (features * mask_f).sum(dim=-1) / lengths

    neg_inf = torch.finfo(features.dtype).min
    masked_for_max = features.masked_fill(~valid_mask.unsqueeze(1), neg_inf)
    max_pool = masked_for_max.max(dim=-1).values
    # Guard completely padded rows (e.g., zero-padded windows in a variable-K mini-batch).
    empty_rows = ~valid_mask.any(dim=-1, keepdim=True)
    max_pool = max_pool.masked_fill(empty_rows, 0.0)

    return torch.cat([mean_pool, max_pool], dim=-1)


class TemporalEvidenceEncoder(nn.Module):
    """Record-level temporal encoder mapping multi-window sequences to 256-D vectors.

    Architecture:
      1. Three residual TCN blocks (channels=64, kernel=5, dilations=1,2,4).
      2. Masked window-level mean + max pooling -> 128-D per window.
      3. Masked record-level mean + max pooling across all windows -> 256-D per record.
    """

    def __init__(
        self,
        in_channels: int = 12,
        hidden_channels: int = 64,
        kernel_size: int = 5,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        blocks = []
        ch_in = in_channels
        for dil in dilations:
            blocks.append(
                TCNResidualBlock(
                    in_channels=ch_in,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=int(dil),
                    dropout=dropout,
                )
            )
            ch_in = hidden_channels
        self.tcn = nn.Sequential(*blocks)
        self.window_dim = hidden_channels * 2
        self.record_dim = hidden_channels * 4

    def forward(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a batch of multi-window records into record-level embeddings.

        Args:
            windows: Float tensor of shape [B, K, C, L].
            sample_mask: Bool tensor of shape [B, K, L] marking original samples.
            window_mask: Bool tensor of shape [B, K] marking valid windows per record.

        Returns:
            Record-level temporal evidence z of shape [B, 256].
        """
        bsz, max_k, n_ch, win_len = windows.shape
        flat_windows = windows.reshape(bsz * max_k, n_ch, win_len)
        flat_sample_mask = sample_mask.reshape(bsz * max_k, win_len)
        flat_valid_win = window_mask.reshape(bsz * max_k)

        # Process only valid windows so BatchNorm1d statistics are never biased by zero-padded slots.
        window_repr_flat = windows.new_zeros((bsz * max_k, self.window_dim))
        if flat_valid_win.any():
            encoded = self.tcn(flat_windows[flat_valid_win])
            valid_repr = masked_mean_max_pool_1d(encoded, flat_sample_mask[flat_valid_win])
            window_repr_flat[flat_valid_win] = valid_repr

        window_repr = window_repr_flat.reshape(bsz, max_k, self.window_dim)  # [B, K, 128]

        # Aggregate across valid windows of each record -> [B, 256].
        record_repr = masked_mean_max_pool_1d(
            window_repr.transpose(1, 2), window_mask
        )
        return record_repr
