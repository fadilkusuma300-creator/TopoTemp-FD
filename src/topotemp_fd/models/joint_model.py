"""Joint fault-classification and KG-conditioned unordered endpoint-pair diagnosis model.

Architecture overview:
  - Shared temporal encoder (TCN + masked window/record mean-max pooling -> 256-D z_i).
  - Independent six-class linear classification head (256 -> 6).
  - Symmetric unordered endpoint-pair representation:
      e_p = MLP_pair([h_a + h_b, |h_a - h_b|, h_a * h_b])   (192 -> 128 -> 64, GELU, drop 0.10)
  - Class-conditioned pair scoring head:
      s_i(c, p) = MLP_score([z_i, e_c, e_p, z_i * U(e_p)])  (640 -> 256 -> 128 -> 1, GELU, drop 0.20)
  - Joint training objective:
      L = L_type_balanced + L_loc_balanced, using the same training-derived
        inverse-frequency class weights in both branches.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topotemp_fd.constants import FAULT_CLASSES, INSERTION_POINT_IDS
from topotemp_fd.graph.knowledge_graph import DeviceKnowledgeGraph
from topotemp_fd.models.graph_encoders import (
    AttributeEndpointIDEncoder,
    AttributeOnlyEncoder,
    RelationAwareGraphEncoder,
    TwoLayerGCNEncoder,
)
from topotemp_fd.models.tcn import TemporalEvidenceEncoder

ENDPOINT_ID_TO_LOCAL_IDX: Dict[str, int] = {ep: i for i, ep in enumerate(INSERTION_POINT_IDS)}


class SymmetricPairScorer(nn.Module):
    """Permutation-invariant unordered endpoint-pair scorer conditioned on fault class."""

    def __init__(
        self,
        record_dim: int = 256,
        graph_dim: int = 64,
        pair_hidden_dim: int = 128,
        pair_dropout: float = 0.10,
        score_hidden_dims: Tuple[int, int] = (256, 128),
        score_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.mlp_pair = nn.Sequential(
            nn.Linear(graph_dim * 3, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(pair_dropout),
            nn.Linear(pair_hidden_dim, graph_dim),
        )
        self.proj_u = nn.Linear(graph_dim, record_dim)

        score_in_dim = record_dim + graph_dim + graph_dim + record_dim  # 256 + 64 + 64 + 256 = 640
        self.mlp_score = nn.Sequential(
            nn.Linear(score_in_dim, score_hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(score_dropout),
            nn.Linear(score_hidden_dims[0], score_hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(score_dropout),
            nn.Linear(score_hidden_dims[1], 1),
        )

    def encode_pairs(
        self,
        endpoint_repr: torch.Tensor,
        pair_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute permutation-invariant representations e_p for candidate pairs.

        Args:
            endpoint_repr: Tensor of shape [24, graph_dim].
            pair_indices: Long tensor of shape [M, 2] indexing endpoint_repr.

        Returns:
            Pair representations e_p of shape [M, graph_dim].
        """
        h_a = endpoint_repr[pair_indices[:, 0]]
        h_b = endpoint_repr[pair_indices[:, 1]]
        sym_feat = torch.cat([h_a + h_b, torch.abs(h_a - h_b), h_a * h_b], dim=-1)
        return self.mlp_pair(sym_feat)

    def score_candidates(
        self,
        record_feat: torch.Tensor,
        class_repr: torch.Tensor,
        pair_repr: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unnormalized location scores s_i(c, p) for M candidate pairs of one record.

        Args:
            record_feat: Single record vector z_i of shape [256].
            class_repr: Fault-class representation e_c of shape [64].
            pair_repr: Candidate pair representations e_p of shape [M, 64].

        Returns:
            Score tensor of shape [M].
        """
        num_cand = pair_repr.shape[0]
        z_exp = record_feat.unsqueeze(0).expand(num_cand, -1)  # [M, 256]
        ec_exp = class_repr.unsqueeze(0).expand(num_cand, -1)  # [M, 64]
        interaction = z_exp * self.proj_u(pair_repr)  # [M, 256]
        joint = torch.cat([z_exp, ec_exp, pair_repr, interaction], dim=-1)  # [M, 640]
        return self.mlp_score(joint).squeeze(-1)  # [M]


def _build_structure_encoder(
    structure_mode: str,
    kg: DeviceKnowledgeGraph,
    graph_dim: int = 64,
) -> nn.Module:
    if structure_mode in ("relation_aware_kg", "rewired_kg"):
        return RelationAwareGraphEncoder(kg=kg, hidden_dim=graph_dim)
    if structure_mode == "two_layer_gcn":
        return TwoLayerGCNEncoder(kg=kg, hidden_dim=graph_dim)
    if structure_mode == "attribute_only":
        return AttributeOnlyEncoder(kg=kg, hidden_dim=graph_dim)
    if structure_mode == "attribute_endpoint_id":
        return AttributeEndpointIDEncoder(kg=kg, hidden_dim=graph_dim)
    raise ValueError(f"Unsupported structure_mode: '{structure_mode}'.")


class TopoTempFDModel(nn.Module):
    """Unified fault-classification and class-conditioned location diagnosis model."""

    def __init__(
        self,
        kg: DeviceKnowledgeGraph,
        structure_mode: str = "relation_aware_kg",
        in_channels: int = 12,
        tcn_channels: int = 64,
        tcn_kernel_size: int = 5,
        tcn_dilations: Sequence[int] = (1, 2, 4),
        tcn_dropout: float = 0.20,
        graph_dim: int = 64,
        pair_hidden_dim: int = 128,
        pair_dropout: float = 0.10,
        score_hidden_dims: Tuple[int, int] = (256, 128),
        score_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.structure_mode = structure_mode

        self.temporal_encoder = TemporalEvidenceEncoder(
            in_channels=in_channels,
            hidden_channels=tcn_channels,
            kernel_size=tcn_kernel_size,
            dilations=tcn_dilations,
            dropout=tcn_dropout,
        )
        self.classifier_head = nn.Linear(self.temporal_encoder.record_dim, len(FAULT_CLASSES))
        self.structure_encoder = _build_structure_encoder(
            structure_mode=structure_mode, kg=kg, graph_dim=graph_dim
        )
        self.pair_scorer = SymmetricPairScorer(
            record_dim=self.temporal_encoder.record_dim,
            graph_dim=graph_dim,
            pair_hidden_dim=pair_hidden_dim,
            pair_dropout=pair_dropout,
            score_hidden_dims=score_hidden_dims,
            score_dropout=score_dropout,
        )

    def encode_temporal(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.temporal_encoder(windows, sample_mask, window_mask)
        cls_logits = self.classifier_head(z)
        return z, cls_logits

    def _pair_list_to_tensor(
        self,
        pairs: Sequence[Tuple[str, str]],
        device: torch.device,
    ) -> torch.Tensor:
        idx_pairs = [
            (ENDPOINT_ID_TO_LOCAL_IDX[a], ENDPOINT_ID_TO_LOCAL_IDX[b])
            for a, b in pairs
        ]
        return torch.tensor(idx_pairs, dtype=torch.long, device=device)

    def compute_joint_loss(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
        class_targets: torch.Tensor,
        pos_pairs: Sequence[Tuple[str, str]],
        candidate_sets: Dict[str, List[Tuple[str, str]]],
        class_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the class-balanced joint negative log-likelihood.

        The same training-derived inverse-frequency class weights are applied to
        classification and true-class-conditional endpoint localization. Every
        record must have a training-supported candidate pair in its true class.
        """
        device = windows.device
        z, cls_logits = self.encode_temporal(windows, sample_mask, window_mask)

        if class_weights is None:
            sample_weights = torch.ones(
                class_targets.shape[0], dtype=cls_logits.dtype, device=device
            )
        else:
            sample_weights = class_weights[class_targets].to(dtype=cls_logits.dtype)
        weight_sum = sample_weights.sum().clamp_min(torch.finfo(cls_logits.dtype).eps)

        type_losses = F.cross_entropy(cls_logits, class_targets, reduction="none")
        l_type = torch.sum(type_losses * sample_weights) / weight_sum

        endpoint_repr, class_repr = self.structure_encoder()

        # Pre-encode class candidate pair sets once per forward pass.
        encoded_cands: Dict[int, Tuple[List[Tuple[str, str]], torch.Tensor]] = {}
        for cls_idx, cls_name in enumerate(FAULT_CLASSES):
            cands = candidate_sets[cls_name]
            if not cands:
                continue
            pair_idx_tensor = self._pair_list_to_tensor(cands, device=device)
            encoded_cands[cls_idx] = (cands, self.pair_scorer.encode_pairs(endpoint_repr, pair_idx_tensor))

        loc_losses: List[torch.Tensor] = []
        loc_weights: List[torch.Tensor] = []
        for i in range(z.shape[0]):
            y_i = int(class_targets[i].item())
            if y_i not in encoded_cands:
                raise ValueError(
                    f"No training-supported candidate pairs for true class '{FAULT_CLASSES[y_i]}'."
                )
            cands, cand_repr = encoded_cands[y_i]
            true_pair = pos_pairs[i]
            if true_pair not in cands:
                raise ValueError(
                    f"True endpoint pair {true_pair} is absent from the training-supported "
                    f"candidate set for class '{FAULT_CLASSES[y_i]}'."
                )
            target_cand_idx = cands.index(true_pair)
            scores = self.pair_scorer.score_candidates(z[i], class_repr[y_i], cand_repr)
            target_tensor = torch.tensor(target_cand_idx, dtype=torch.long, device=device)
            loc_loss = F.cross_entropy(
                scores.unsqueeze(0), target_tensor.unsqueeze(0), reduction="none"
            ).squeeze(0)
            loc_losses.append(loc_loss)
            loc_weights.append(sample_weights[i])

        loc_loss_tensor = torch.stack(loc_losses)
        loc_weight_tensor = torch.stack(loc_weights)
        l_loc = torch.sum(loc_loss_tensor * loc_weight_tensor) / loc_weight_tensor.sum().clamp_min(
            torch.finfo(cls_logits.dtype).eps
        )

        total_loss = l_type + l_loc
        return total_loss, l_type, l_loc, cls_logits

    @torch.no_grad()
    def predict_batch(
        self,
        windows: torch.Tensor,
        sample_mask: torch.Tensor,
        window_mask: torch.Tensor,
        candidate_sets: Dict[str, List[Tuple[str, str]]],
        true_class_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Run hierarchical inference: classify fault type, then score candidate pairs.

        Produces both end-to-end predictions (conditioned on predicted class c_hat)
        and Oracle location predictions (conditioned on true class y, when supplied).
        """
        device = windows.device
        z, cls_logits = self.encode_temporal(windows, sample_mask, window_mask)
        cls_probs = torch.softmax(cls_logits, dim=-1)
        pred_cls_indices = torch.argmax(cls_probs, dim=-1)

        endpoint_repr, class_repr = self.structure_encoder()
        encoded_cands: Dict[int, Tuple[List[Tuple[str, str]], torch.Tensor]] = {}
        for cls_idx, cls_name in enumerate(FAULT_CLASSES):
            cands = candidate_sets[cls_name]
            if not cands:
                continue
            pair_idx_tensor = self._pair_list_to_tensor(cands, device=device)
            encoded_cands[cls_idx] = (cands, self.pair_scorer.encode_pairs(endpoint_repr, pair_idx_tensor))

        e2e_pred_pairs: List[Tuple[str, str]] = []
        oracle_pred_pairs: List[Optional[Tuple[str, str]]] = []
        oracle_score_dicts: List[Optional[Dict[Tuple[str, str], float]]] = []

        for i in range(z.shape[0]):
            pred_c = int(pred_cls_indices[i].item())
            if pred_c not in encoded_cands:
                raise RuntimeError(
                    f"No training-supported candidate pairs available for predicted class "
                    f"'{FAULT_CLASSES[pred_c]}'."
                )
            cands_pred, repr_pred = encoded_cands[pred_c]
            scores_pred = self.pair_scorer.score_candidates(z[i], class_repr[pred_c], repr_pred)
            best_idx = int(torch.argmax(scores_pred).item())
            e2e_pred_pairs.append(cands_pred[best_idx])

            if true_class_targets is not None:
                true_c = int(true_class_targets[i].item())
                if true_c not in encoded_cands:
                    raise RuntimeError(
                        f"No training-supported candidate pairs available for true class "
                        f"'{FAULT_CLASSES[true_c]}'."
                    )
                cands_true, repr_true = encoded_cands[true_c]
                scores_true = self.pair_scorer.score_candidates(z[i], class_repr[true_c], repr_true)
                best_oracle = int(torch.argmax(scores_true).item())
                oracle_pred_pairs.append(cands_true[best_oracle])
                oracle_score_dicts.append(
                    {pair: float(scores_true[k].item()) for k, pair in enumerate(cands_true)}
                )
            else:
                oracle_pred_pairs.append(None)
                oracle_score_dicts.append(None)

        return {
            "pred_class_indices": pred_cls_indices.cpu().numpy(),
            "class_probs": cls_probs.cpu().numpy(),
            "e2e_pred_pairs": e2e_pred_pairs,
            "oracle_pred_pairs": oracle_pred_pairs,
            "oracle_score_dicts": oracle_score_dicts,
        }
