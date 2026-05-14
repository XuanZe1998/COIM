from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class PEPolicyValueNet(nn.Module):
    def __init__(self, node_dim: int, aux_dim: int, hidden_dim: int):
        super().__init__()
        # 将结构表征和策略辅助特征拼接后，输出选点 logits 与状态价值。
        self.node_fusion = nn.Sequential(
            nn.Linear(node_dim + aux_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, 1)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, node_embeddings: torch.Tensor, aux_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = self.node_fusion(torch.cat([node_embeddings, aux_features], dim=-1))
        logits = self.actor(fused).squeeze(-1)
        # Critic 同时利用均值池化和最大池化捕获全局状态。
        pooled_mean = fused.mean(dim=0)
        pooled_max = fused.max(dim=0).values
        value = self.critic(torch.cat([pooled_mean, pooled_max], dim=0)).squeeze(-1)
        return logits, value, fused


class BoundaryMetaNetwork(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        # 为边界节点学习一个门控系数，决定是否向跨社区方向偏移概率。
        self.gate = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_prob: torch.Tensor,
        cross_prob: torch.Tensor,
        fairness_weight: torch.Tensor,
        boundary_strength: torch.Tensor,
    ) -> torch.Tensor:
        # 输入只保留与跨社区扩散直接相关的四个量。
        meta_input = torch.stack([node_prob, cross_prob, fairness_weight, boundary_strength], dim=-1)
        return torch.sigmoid(self.gate(meta_input)).squeeze(-1)
