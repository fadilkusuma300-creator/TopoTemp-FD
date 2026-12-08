"""Structure and graph encoders for device topology representation.

Provides four structure encoders sharing the same 64-D output interface
`(endpoint_embeddings [24, 64], class_embeddings [6, 64])`:
  1. RelationAwareGraphEncoder: One-layer bidirectional relation-aware attention
     encoder with residual connection and LayerNorm over E_mp (146 edges, 10 relation types).
  2. TwoLayerGCNEncoder: Two-layer untyped GCN on E_fact (Kipf & Welling, 2017).
  3. AttributeOnlyEncoder: Static 7-D winding one-hot + normalized turn percentage
     without node-ID embeddings or message passing.
  4. AttributeEndpointIDEncoder: Learned 24 endpoint-ID embeddings plus 7-D static
     engineering attributes and class representations with all message passing disabled.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from topotemp_fd.constants import (
    FAULT_CLASSES,
    INSERTION_POINT_IDS,
    MP_RELATION_TYPES,
    NODE_TYPES,
)
from topotemp_fd.graph.knowledge_graph import DeviceKnowledgeGraph


class _BaseNodeInitializer(nn.Module):
    """Shared node initializer: h_v^(0) = e_type(v) + e_id(v) + W_a * a_v."""

    def __init__(self, kg: DeviceKnowledgeGraph, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.type_emb = nn.Embedding(len(NODE_TYPES), hidden_dim)
        self.id_emb = nn.Embedding(kg.num_nodes, hidden_dim)
        self.attr_proj = nn.Linear(1, hidden_dim, bias=False)

        self.register_buffer(
            "node_type_ids",
            torch.from_numpy(kg.node_type_indices()),
        )
        self.register_buffer(
            "node_ids",
            torch.arange(kg.num_nodes, dtype=torch.long),
        )
        self.register_buffer(
            "node_attrs",
            torch.from_numpy(kg.node_scalar_attributes()),
        )
        self.register_buffer(
            "endpoint_node_indices",
            torch.tensor([kg.node_to_idx[ep] for ep in INSERTION_POINT_IDS], dtype=torch.long),
        )
        self.register_buffer(
            "class_node_indices",
            torch.tensor([kg.node_to_idx[fc] for fc in FAULT_CLASSES], dtype=torch.long),
        )

    def initial_node_features(self) -> torch.Tensor:
        return (
            self.type_emb(self.node_type_ids)
            + self.id_emb(self.node_ids)
            + self.attr_proj(self.node_attrs)
        )


class RelationAwareGraphEncoder(_BaseNodeInitializer):
    """One-layer relation-aware attention graph encoder over E_mp = E_fact U E_fact^{-1}.

    Equations:
      g_{u,r,v} = a^T tanh(W_s h_u + W_t h_v + b_r)
      alpha_{u,r,v} = softmax_{(u',r') in N(v)}(g_{u',r',v})
      h_v' = LayerNorm(h_v + sum_{(u,r,v) in E_mp} alpha_{u,r,v} W_r h_u)
    """

    def __init__(self, kg: DeviceKnowledgeGraph, hidden_dim: int = 64) -> None:
        super().__init__(kg=kg, hidden_dim=hidden_dim)
        num_mp_rels = len(MP_RELATION_TYPES)

        self.w_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rel_bias = nn.Embedding(num_mp_rels, hidden_dim)
        self.attn_vec = nn.Parameter(torch.empty(hidden_dim))
        nn.init.xavier_uniform_(self.attn_vec.unsqueeze(0))

        # Separate relation-specific transformation matrix W_r for each forward and inverse relation.
        # Initialize each 2-D matrix W_r individually so Xavier fan_in/fan_out equals hidden_dim.
        self.rel_weights = nn.Parameter(torch.empty(num_mp_rels, hidden_dim, hidden_dim))
        for r_idx in range(num_mp_rels):
            nn.init.xavier_uniform_(self.rel_weights[r_idx])

        self.layer_norm = nn.LayerNorm(hidden_dim)

        src_idx, dst_idx, rel_idx = kg.build_mp_edges()
        self.register_buffer("edge_src", torch.from_numpy(src_idx))
        self.register_buffer("edge_dst", torch.from_numpy(dst_idx))
        self.register_buffer("edge_rel", torch.from_numpy(rel_idx))

        # Precompute [num_nodes, num_edges] incidence mask for deterministic segmented softmax.
        num_nodes = kg.num_nodes
        num_edges = len(dst_idx)
        dst_mask = torch.zeros((num_nodes, num_edges), dtype=torch.bool)
        dst_mask[self.edge_dst, torch.arange(num_edges)] = True
        self.register_buffer("dst_incidence_mask", dst_mask)
        self.register_buffer("has_incoming", dst_mask.any(dim=1))

    def encode_all_nodes(self) -> torch.Tensor:
        h0 = self.initial_node_features()  # [V, D]
        h_u = h0[self.edge_src]  # [E, D]
        h_v = h0[self.edge_dst]  # [E, D]

        # Relation-conditioned additive attention logits.
        pre_act = self.w_src(h_u) + self.w_dst(h_v) + self.rel_bias(self.edge_rel)
        edge_logits = torch.matmul(torch.tanh(pre_act), self.attn_vec)  # [E]

        # Target-neighborhood softmax over incoming edges N(v); isolated nodes receive zero message.
        neg_inf = torch.finfo(edge_logits.dtype).min
        expanded_logits = edge_logits.unsqueeze(0).expand_as(self.dst_incidence_mask)
        masked_logits = expanded_logits.masked_fill(~self.dst_incidence_mask, neg_inf)

        # Avoid NaN in softmax on isolated metadata-only nodes (e.g., 8 measurement nodes).
        safe_logits = masked_logits.masked_fill(~self.has_incoming.unsqueeze(1), 0.0)
        attn_matrix = torch.softmax(safe_logits, dim=1)
        attn_matrix = attn_matrix * self.dst_incidence_mask.to(dtype=attn_matrix.dtype)  # [V, E]

        # Relation-specific message transform W_r h_u and neighborhood aggregation.
        w_r = self.rel_weights[self.edge_rel]  # [E, D, D]
        messages = torch.bmm(w_r, h_u.unsqueeze(-1)).squeeze(-1)  # [E, D]
        aggregated = torch.matmul(attn_matrix, messages)  # [V, D]

        return self.layer_norm(h0 + aggregated)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        all_nodes = self.encode_all_nodes()
        return all_nodes[self.endpoint_node_indices], all_nodes[self.class_node_indices]


class TwoLayerGCNEncoder(_BaseNodeInitializer):
    """Two-layer untyped GCN control on E_fact with collapsed relation types."""

    def __init__(self, kg: DeviceKnowledgeGraph, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__(kg=kg, hidden_dim=hidden_dim)
        self.register_buffer("norm_adj", torch.from_numpy(kg.build_normalized_adjacency()).float())
        self.lin1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.initial_node_features()
        h1 = self.drop(self.act(self.lin1(torch.matmul(self.norm_adj, h0))))
        h2 = self.lin2(torch.matmul(self.norm_adj, h1))
        out = self.layer_norm(h0 + h2)
        return out[self.endpoint_node_indices], out[self.class_node_indices]


class AttributeOnlyEncoder(nn.Module):
    """Static engineering-attribute control without node-ID embeddings or message passing.

    Maps 7-D candidate endpoint attributes (6-D winding one-hot + 1-D normalized turn %)
    and 6-D fault-class one-hot vectors into the shared 64-D representation space.
    """

    def __init__(self, kg: DeviceKnowledgeGraph, hidden_dim: int = 64) -> None:
        super().__init__()
        endpoint_attrs = kg.endpoint_attribute_matrix()  # [24, 7]
        self.register_buffer("endpoint_attrs", torch.from_numpy(endpoint_attrs))
        self.register_buffer("class_onehot", torch.eye(len(FAULT_CLASSES), dtype=torch.float32))

        self.endpoint_proj = nn.Linear(endpoint_attrs.shape[1], hidden_dim)
        self.class_proj = nn.Linear(len(FAULT_CLASSES), hidden_dim)
        self.endpoint_norm = nn.LayerNorm(hidden_dim)
        self.class_norm = nn.LayerNorm(hidden_dim)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ep_repr = self.endpoint_norm(self.endpoint_proj(self.endpoint_attrs))
        cls_repr = self.class_norm(self.class_proj(self.class_onehot))
        return ep_repr, cls_repr


class AttributeEndpointIDEncoder(nn.Module):
    """Endpoint-identity + engineering-attribute control with all graph propagation disabled."""

    def __init__(self, kg: DeviceKnowledgeGraph, hidden_dim: int = 64) -> None:
        super().__init__()
        endpoint_attrs = kg.endpoint_attribute_matrix()  # [24, 7]
        self.register_buffer("endpoint_attrs", torch.from_numpy(endpoint_attrs))
        self.register_buffer("endpoint_ids", torch.arange(len(INSERTION_POINT_IDS), dtype=torch.long))
        self.register_buffer("class_ids", torch.arange(len(FAULT_CLASSES), dtype=torch.long))

        self.endpoint_id_emb = nn.Embedding(len(INSERTION_POINT_IDS), hidden_dim)
        self.endpoint_attr_proj = nn.Linear(endpoint_attrs.shape[1], hidden_dim)
        self.class_emb = nn.Embedding(len(FAULT_CLASSES), hidden_dim)
        self.endpoint_norm = nn.LayerNorm(hidden_dim)
        self.class_norm = nn.LayerNorm(hidden_dim)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ep_repr = self.endpoint_norm(
            self.endpoint_id_emb(self.endpoint_ids) + self.endpoint_attr_proj(self.endpoint_attrs)
        )
        cls_repr = self.class_norm(self.class_emb(self.class_ids))
        return ep_repr, cls_repr
