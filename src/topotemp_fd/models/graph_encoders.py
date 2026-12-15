"""Structure and graph encoders for device topology representation.

Provides four structure encoders sharing the same 64-D output interface
`(endpoint_embeddings [24, 64], class_embeddings [6, 64])`:
  1. RelationAwareGraphEncoder: One-layer relation-aware attention over the 70
     direct incoming messages to the 24 endpoint and six fault-class scoring nodes.
  2. TwoLayerGCNEncoder: Two-layer untyped GCN on E_fact (Kipf & Welling, 2017).
  3. AttributeOnlyEncoder: Static 7-D winding one-hot + normalized turn percentage
     without node-ID embeddings or message passing.
  4. AttributeEndpointIDEncoder: Learned 24 endpoint-ID embeddings plus 7-D static
     engineering attributes and class representations with all message passing disabled.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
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
    """One-layer relation-aware attention for the endpoint and class scoring nodes.

    The 146-edge computational graph is retained in the device schema, while this
    encoder aggregates only the 70 direct messages entering its 30 scoring nodes.

    Equations for each scoring node v:
      g_{u,r,v} = a^T tanh(W_s h_u + W_t h_v + b_r)
      alpha_{u,r,v} = softmax_{(u',r') in N(v)}(g_{u',r',v})
      h_v' = LayerNorm(h_v + sum_{(u,r,v) in N(v)} alpha_{u,r,v} W_r h_u)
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
        scoring_nodes = torch.cat([self.endpoint_node_indices, self.class_node_indices])
        scoring_node_ids = scoring_nodes.cpu().numpy()
        edge_mask = np.isin(dst_idx, scoring_node_ids)
        selected_src = src_idx[edge_mask]
        selected_dst = dst_idx[edge_mask]
        selected_rel = rel_idx[edge_mask]

        dst_to_local = np.full(kg.num_nodes, -1, dtype=np.int64)
        dst_to_local[scoring_node_ids] = np.arange(len(scoring_node_ids), dtype=np.int64)
        selected_dst_local = dst_to_local[selected_dst]

        self.register_buffer("scoring_node_indices", scoring_nodes)
        self.register_buffer("edge_src", torch.from_numpy(selected_src))
        self.register_buffer("edge_dst", torch.from_numpy(selected_dst))
        self.register_buffer("edge_dst_local", torch.from_numpy(selected_dst_local))
        self.register_buffer("edge_rel", torch.from_numpy(selected_rel))

        # Only the scorer's 30 target nodes are updated; their direct incoming
        # neighborhoods contain 64 endpoint messages and six class-mechanism messages.
        num_scoring_nodes = len(scoring_node_ids)
        num_edges = len(selected_dst)
        if num_scoring_nodes != 30 or num_edges != 70:
            raise ValueError(
                "The scoring-node message graph must contain 30 nodes and 70 direct messages; "
                f"received {num_scoring_nodes} nodes and {num_edges} messages."
            )
        dst_mask = torch.zeros((num_scoring_nodes, num_edges), dtype=torch.bool)
        dst_mask[self.edge_dst_local, torch.arange(num_edges)] = True
        if not bool(dst_mask.any(dim=1).all()):
            raise ValueError("Every scoring node must receive at least one direct message.")
        self.register_buffer("dst_incidence_mask", dst_mask)

    def encode_scoring_nodes(self) -> torch.Tensor:
        h0 = self.initial_node_features()  # [V, D]
        h_u = h0[self.edge_src]  # [70, D]
        h_v = h0[self.edge_dst]  # [70, D]

        # Relation-conditioned additive attention logits.
        pre_act = self.w_src(h_u) + self.w_dst(h_v) + self.rel_bias(self.edge_rel)
        edge_logits = torch.matmul(torch.tanh(pre_act), self.attn_vec)  # [70]

        # Normalize attention over the direct incoming neighborhood of each scoring node.
        neg_inf = torch.finfo(edge_logits.dtype).min
        expanded_logits = edge_logits.unsqueeze(0).expand_as(self.dst_incidence_mask)
        masked_logits = expanded_logits.masked_fill(~self.dst_incidence_mask, neg_inf)
        attn_matrix = torch.softmax(masked_logits, dim=1)
        attn_matrix = attn_matrix * self.dst_incidence_mask.to(dtype=attn_matrix.dtype)

        # Relation-specific message transform and aggregation for scoring nodes only.
        w_r = self.rel_weights[self.edge_rel]  # [70, D, D]
        messages = torch.bmm(w_r, h_u.unsqueeze(-1)).squeeze(-1)  # [70, D]
        aggregated = torch.matmul(attn_matrix, messages)  # [30, D]
        h_scoring = h0[self.scoring_node_indices]
        return self.layer_norm(h_scoring + aggregated)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        scoring_repr = self.encode_scoring_nodes()
        n_endpoints = len(self.endpoint_node_indices)
        return scoring_repr[:n_endpoints], scoring_repr[n_endpoints:]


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
