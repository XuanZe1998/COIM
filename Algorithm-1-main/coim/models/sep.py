from __future__ import annotations

import torch
import torch.nn as nn


class SEPPredictor(nn.Module):
    def __init__(self, num_nodes: int, node_dim: int, hidden_dim: int, num_heads: int, num_layers: int):
        super().__init__()
        # SEP: 根据历史图嵌入和历史动作，预测对手下一步更可能攻击哪些节点。
        self.graph_proj = nn.Linear(node_dim, hidden_dim)
        self.action_proj = nn.Linear(num_nodes, hidden_dim)
        self.lstm = nn.LSTM(input_size=hidden_dim * 2, hidden_size=hidden_dim, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            dropout=0.0,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.node_head = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        history_graph_embeddings: torch.Tensor,
        history_actions: torch.Tensor,
        current_node_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        # 先编码历史，再把历史上下文和当前节点嵌入拼接到节点头进行打分。
        graph_tokens = self.graph_proj(history_graph_embeddings)
        action_tokens = self.action_proj(history_actions)
        seq = torch.cat([graph_tokens, action_tokens], dim=-1)
        lstm_out, _ = self.lstm(seq)
        encoded = self.transformer(lstm_out)
        context = encoded[:, -1, :]
        context_expand = context.unsqueeze(1).expand(-1, current_node_embeddings.shape[1], -1)
        node_input = torch.cat([current_node_embeddings, context_expand], dim=-1)
        return self.node_head(node_input).squeeze(-1)
