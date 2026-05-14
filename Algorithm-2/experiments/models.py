from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import GraphSnapshot


class SignedGraphEncoder(nn.Module):
    """Message-passing encoder for signed weighted directed snapshots."""

    def __init__(self, in_dim: int, hidden_dim: int, layers: int = 2):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.message_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim + 3, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(max(1, layers))
            ]
        )
        self.update_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                )
                for _ in range(max(1, layers))
            ]
        )
        self.graph_proj = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())

    def forward(self, features: torch.Tensor, snapshot: GraphSnapshot) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input(features)
        device = h.device
        if snapshot.num_edges == 0:
            pooled = torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)
            return h, self.graph_proj(pooled)

        src = torch.as_tensor(snapshot.edge_src, dtype=torch.long, device=device)
        dst = torch.as_tensor(snapshot.edge_dst, dtype=torch.long, device=device)
        weight = torch.as_tensor(snapshot.edge_weight, dtype=torch.float32, device=device)
        interaction = torch.as_tensor(snapshot.edge_interaction, dtype=torch.float32, device=device)
        edge_feat = torch.stack([weight, torch.abs(weight), interaction], dim=-1)

        for msg_mlp, upd_mlp in zip(self.message_mlps, self.update_mlps):
            src_h = h[src]
            signed_gate = torch.tanh(weight).unsqueeze(-1)
            msg = msg_mlp(torch.cat([src_h, edge_feat], dim=-1)) * signed_gate
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
            norm = torch.zeros(h.shape[0], 1, dtype=torch.float32, device=device)
            norm.index_add_(0, dst, torch.abs(weight).unsqueeze(-1) + 1.0e-4)
            agg = agg / torch.clamp(norm, min=1.0)
            h = h + upd_mlp(torch.cat([h, agg], dim=-1))
        pooled = torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)
        return h, self.graph_proj(pooled)


class SEPPredictor(nn.Module):
    """Sequential Enemy Predictor."""

    def __init__(self, num_nodes: int, node_dim: int, hidden_dim: int, heads: int, layers: int):
        super().__init__()
        self.graph_proj = nn.Linear(node_dim, hidden_dim)
        self.action_proj = nn.Linear(num_nodes, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim * 2, hidden_dim, batch_first=True)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(1, heads),
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=max(1, layers))
        self.node_head = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, history_graphs: torch.Tensor, history_actions: torch.Tensor, node_embeddings: torch.Tensor) -> torch.Tensor:
        graph_tokens = self.graph_proj(history_graphs)
        action_tokens = self.action_proj(history_actions)
        seq = torch.cat([graph_tokens, action_tokens], dim=-1)
        lstm_out, _ = self.lstm(seq)
        encoded = self.transformer(lstm_out)
        context = encoded[:, -1, :]
        context = context.unsqueeze(1).expand(-1, node_embeddings.shape[1], -1)
        return self.node_head(torch.cat([node_embeddings, context], dim=-1)).squeeze(-1)


class PolicyValueCBCNet(nn.Module):
    """Prediction-enhanced actor, critic and CBC meta head."""

    def __init__(self, node_dim: int, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(node_dim + feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, 1)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim * 2 + node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.cbc_head = nn.Sequential(
            nn.Linear(hidden_dim + 5, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_embeddings: torch.Tensor,
        graph_embedding: torch.Tensor,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = self.fusion(torch.cat([node_embeddings, features], dim=-1))
        base_logits = self.actor(fused).squeeze(-1)
        pred_opp = features[:, -1]
        fair = features[:, 12]
        boundary = features[:, 9]
        boundary_strength = features[:, 10]
        bridge = features[:, 8]
        cbc_input = torch.cat(
            [
                fused,
                pred_opp.unsqueeze(-1),
                fair.unsqueeze(-1),
                boundary.unsqueeze(-1),
                boundary_strength.unsqueeze(-1),
                bridge.unsqueeze(-1),
            ],
            dim=-1,
        )
        cbc_delta = self.cbc_head(cbc_input).squeeze(-1)
        pooled = torch.cat([fused.mean(dim=0), fused.max(dim=0).values, graph_embedding], dim=-1)
        value = self.critic(pooled).squeeze(-1)
        return base_logits, value, cbc_delta, fused


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = logits.clone()
    logits[~mask] = -1.0e9
    probs = F.softmax(logits, dim=-1)
    probs = probs * mask.float()
    probs = probs / torch.clamp(probs.sum(), min=1.0e-8)
    return probs
