from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from coim.data.graph_data import GraphSnapshot


class EdgeAwareGraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        # 节点状态、邻居状态和边特征分别投影后，再做注意力聚合。
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_proj = nn.Linear(2, hidden_dim)
        self.attn = nn.Linear(hidden_dim * 3, 1)
        self.output_proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, features: torch.Tensor, snapshot: GraphSnapshot) -> Tuple[torch.Tensor, torch.Tensor]:
        # 输出既包含节点嵌入，也包含整张图的平均嵌入。
        hidden = F.relu(self.input_proj(features))
        outputs = []

        for node in range(hidden.shape[0]):
            self_state = self.self_proj(hidden[node])
            neighbors = snapshot.undirected_neighbors[node]
            if len(neighbors) == 0:
                # 孤立节点没有邻居时，退化为仅使用自身状态。
                outputs.append(F.relu(self.output_proj(torch.cat([self_state, self_state], dim=0))))
                continue

            neighbor_idx = torch.as_tensor(neighbors, dtype=torch.long, device=hidden.device)
            edge_feat = torch.as_tensor(snapshot.undirected_edge_features[node], dtype=torch.float32, device=hidden.device)
            neighbor_state = self.neighbor_proj(hidden[neighbor_idx])
            self_expand = self_state.unsqueeze(0).expand_as(neighbor_state)
            edge_state = self.edge_proj(edge_feat)
            attn_input = torch.cat([self_expand, neighbor_state, edge_state], dim=-1)
            # 注意力分数决定当前节点更该关注哪些邻居和哪类边关系。
            attn_score = torch.softmax(self.attn(torch.tanh(attn_input)).squeeze(-1), dim=0)
            aggregated = torch.sum(attn_score.unsqueeze(-1) * (neighbor_state + edge_state), dim=0)
            outputs.append(F.relu(self.output_proj(torch.cat([self_state, aggregated], dim=0))))

        node_embeddings = torch.stack(outputs, dim=0)
        graph_embedding = node_embeddings.mean(dim=0)
        return node_embeddings, graph_embedding
