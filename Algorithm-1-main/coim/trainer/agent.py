from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from coim.config import Config
from coim.data.graph_data import GraphSnapshot
from coim.env.coim_env import COIMEnv
from coim.models.gnn import EdgeAwareGraphEncoder
from coim.models.policy import BoundaryMetaNetwork, PEPolicyValueNet
from coim.models.sep import SEPPredictor


@dataclass
class Transition:
    # PPO 更新所需的一条轨迹样本。
    raw_features: np.ndarray
    aux_features: np.ndarray
    snapshot_index: int
    action_nodes: List[int]
    old_log_prob: float
    reward: float
    done: bool
    value: float


class PECGDRLAgent:
    def __init__(self, env: COIMEnv, cfg: Config):
        self.env = env
        self.cfg = cfg
        # raw_dim 是节点原始状态维度，aux_dim 是策略辅助特征维度。
        raw_dim = env.get_raw_features().shape[1]
        aux_dim = env.build_policy_aux(np.zeros(env.num_nodes, dtype=np.float32)).shape[1]

        self.encoder = EdgeAwareGraphEncoder(raw_dim, cfg.hidden_dim).to(cfg.device)
        self.policy = PEPolicyValueNet(cfg.hidden_dim, aux_dim, cfg.hidden_dim).to(cfg.device)
        self.boundary_meta = BoundaryMetaNetwork(cfg.hidden_dim).to(cfg.device)
        self.sep = SEPPredictor(
            env.num_nodes,
            cfg.hidden_dim,
            cfg.hidden_dim,
            cfg.transformer_heads,
            cfg.transformer_layers,
        ).to(cfg.device)

        self.policy_optim = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.policy.parameters()) + list(self.boundary_meta.parameters()),
            lr=cfg.policy_lr,
        )
        self.sep_optim = torch.optim.Adam(self.sep.parameters(), lr=cfg.sep_lr)

        # history_graphs/history_actions 用于构造对手行为预测序列。
        self.history_graphs: Deque[np.ndarray] = deque(maxlen=cfg.history_len)
        self.history_actions: Deque[np.ndarray] = deque(maxlen=cfg.history_len)
        self.prev_sep_distribution: torch.Tensor | None = None

    def init_history(self) -> None:
        # 每个 episode 开始前都清空历史，并用零向量预填满长度。
        self.history_graphs.clear()
        self.history_actions.clear()
        zero_graph = np.zeros(self.cfg.hidden_dim, dtype=np.float32)
        zero_action = np.zeros(self.env.num_nodes, dtype=np.float32)
        for _ in range(self.cfg.history_len):
            self.history_graphs.append(zero_graph.copy())
            self.history_actions.append(zero_action.copy())
        self.prev_sep_distribution = None

    def predict_opponent(self, raw_features: np.ndarray, snapshot_index: int) -> Tuple[np.ndarray, np.ndarray]:
        # 先编码当前图，再结合历史序列预测对手的节点分布。
        snapshot = self._snapshot(snapshot_index)
        feature_tensor = torch.tensor(raw_features, dtype=torch.float32, device=self.cfg.device)
        with torch.no_grad():
            node_embeddings, graph_embedding = self.encoder(feature_tensor, snapshot)
            hist_graphs = self._history_graph_tensor()
            hist_actions = self._history_action_tensor()
            logits = self.sep(hist_graphs, hist_actions, node_embeddings.unsqueeze(0))
            pred = torch.softmax(logits.squeeze(0), dim=0)
        return pred.cpu().numpy().astype(np.float32), graph_embedding.cpu().numpy().astype(np.float32)

    def select_action(
        self,
        raw_features: np.ndarray,
        pred_opp: np.ndarray,
        snapshot_index: int,
    ) -> Tuple[List[int], float, float, np.ndarray]:
        # 策略选点分两层：
        # 1. 先按社区预算选；
        # 2. 若未用完总预算，再从全图高分节点补齐。
        aux_features = self.env.build_policy_aux(pred_opp)
        probs, value = self._policy_distribution(raw_features, aux_features, snapshot_index)
        snapshot = self._snapshot(snapshot_index)
        budgets = self.env.community_budget()

        if self.cfg.budget <= 0:
            return [], 0.0, float(value.item()), aux_features

        chosen: List[int] = []
        prob_np = probs.detach().cpu().numpy()
        for cid, group in enumerate(snapshot.communities):
            local_budget = min(budgets[cid], len(group))
            if local_budget <= 0:
                continue
            # 每个社区内直接取概率最高的若干个节点。
            local_scores = prob_np[group]
            local_idx = np.argpartition(-local_scores, local_budget - 1)[:local_budget]
            chosen.extend(group[local_idx].tolist())

        if len(chosen) < self.cfg.budget:
            remaining = np.setdiff1d(np.arange(self.env.num_nodes), np.array(chosen, dtype=np.int32))
            extra_budget = min(self.cfg.budget - len(chosen), len(remaining))
            if extra_budget > 0:
                remaining_scores = prob_np[remaining]
                extra_idx = np.argpartition(-remaining_scores, extra_budget - 1)[:extra_budget]
                chosen.extend(remaining[extra_idx].tolist())

        selected = sorted(chosen[: self.cfg.budget])
        selected_t = torch.tensor(selected, dtype=torch.long, device=self.cfg.device)
        # 用被选节点概率的对数和作为 PPO 的动作 log_prob。
        log_prob = torch.log(probs[selected_t] + 1e-8).sum().item()
        return selected, log_prob, float(value.item()), aux_features

    def select_opponent_action(self, pred_opp: np.ndarray) -> List[int]:
        # 对手策略是启发式近似：偏向预测概率高、不确定性高且中心性高的节点。
        if self.cfg.budget <= 0:
            return []
        snapshot = self.env.current_snapshot()
        uncertainty = 1.0 - np.abs(self.env.opinions)
        scores = pred_opp + 0.20 * uncertainty + 0.15 * snapshot.centrality - 0.05 * self.env.agent_exposure
        idx = np.argpartition(-scores, self.cfg.budget - 1)[: self.cfg.budget]
        return sorted(idx.tolist())

    def append_history(self, graph_embedding: np.ndarray, opp_mask: np.ndarray) -> None:
        # 每一步只记录图级摘要和对手动作掩码，供下一步 SEP 使用。
        self.history_graphs.append(graph_embedding.astype(np.float32))
        self.history_actions.append(opp_mask.astype(np.float32))

    def update_sep(self, raw_features: np.ndarray, snapshot_index: int, target_action: np.ndarray) -> Dict[str, float]:
        # SEP 通过监督学习拟合“真实对手动作分布”。
        snapshot = self._snapshot(snapshot_index)
        feature_tensor = torch.tensor(raw_features, dtype=torch.float32, device=self.cfg.device)
        with torch.no_grad():
            node_embeddings, _ = self.encoder(feature_tensor, snapshot)

        hist_graphs = self._history_graph_tensor()
        hist_actions = self._history_action_tensor()
        logits = self.sep(hist_graphs, hist_actions, node_embeddings.unsqueeze(0))
        pred = torch.softmax(logits.squeeze(0), dim=0)

        target_tensor = torch.tensor(target_action, dtype=torch.float32, device=self.cfg.device)
        target_dist = target_tensor / torch.clamp(target_tensor.sum(), min=1.0)
        cross_entropy = -(target_dist * torch.log(pred + 1e-8)).sum()
        smooth = torch.tensor(0.0, dtype=torch.float32, device=self.cfg.device)
        if self.prev_sep_distribution is not None:
            # 平滑项抑制相邻两步预测分布的剧烈跳动。
            smooth = F.mse_loss(pred, self.prev_sep_distribution)
        loss = cross_entropy + self.cfg.sep_smooth_weight * smooth

        self.sep_optim.zero_grad()
        loss.backward()
        self.sep_optim.step()

        self.prev_sep_distribution = pred.detach()
        topk = min(self.cfg.budget, self.env.num_nodes)
        # 用 top-k 命中率粗略衡量对手预测质量。
        pred_top = set(torch.topk(pred, k=topk).indices.cpu().tolist())
        true_top = set(np.flatnonzero(target_action).tolist())
        acc = len(pred_top & true_top) / max(topk, 1)
        return {
            "sep_loss": float(loss.item()),
            "sep_ce": float(cross_entropy.item()),
            "sep_smooth": float(smooth.item()),
            "sep_acc": float(acc),
        }

    def update_policy(self, trajectory: List[Transition]) -> Dict[str, float]:
        # 标准 PPO with GAE，同时叠加对手混合 KL 和公平性偏置。
        rewards = [item.reward for item in trajectory]
        values = [item.value for item in trajectory] + [0.0]
        dones = [item.done for item in trajectory]

        advantages = []
        gae = 0.0
        for t in reversed(range(len(trajectory))):
            # 反向递推 GAE。
            mask = 0.0 if dones[t] else 1.0
            delta = rewards[t] + self.cfg.gamma * values[t + 1] * mask - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.cfg.device)
        adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)
        ret_tensor = torch.tensor(returns, dtype=torch.float32, device=self.cfg.device)
        old_log_probs = torch.tensor(
            [item.old_log_prob for item in trajectory], dtype=torch.float32, device=self.cfg.device
        )

        actor_losses = []
        critic_losses = []
        entropy_terms = []
        mix_terms = []
        fairness_terms = []
        for _ in range(self.cfg.ppo_epochs):
            new_log_probs = []
            new_values = []
            entropies = []
            mix_penalties = []
            fairness_bonuses = []

            for item in trajectory:
                probs, value = self._policy_distribution(item.raw_features, item.aux_features, item.snapshot_index)
                selected = torch.tensor(item.action_nodes, dtype=torch.long, device=self.cfg.device)
                new_log_probs.append(torch.log(probs[selected] + 1e-8).sum())
                new_values.append(value)
                entropies.append(-(probs * torch.log(probs + 1e-8)).sum())
                mix_penalties.append(self._mix_kl_loss(probs, item.aux_features))
                # 被选节点公平性权重越高，说明策略越照顾弱势社区。
                fairness_bonuses.append(
                    torch.as_tensor(
                        item.aux_features[selected.cpu().numpy(), 2],
                        dtype=torch.float32,
                        device=self.cfg.device,
                    ).mean()
                )

            new_log_probs_t = torch.stack(new_log_probs)
            new_values_t = torch.stack(new_values)
            entropy_t = torch.stack(entropies).mean()
            mix_t = torch.stack(mix_penalties).mean()
            fairness_t = torch.stack(fairness_bonuses).mean().to(self.cfg.device)

            ratio = torch.exp(new_log_probs_t - old_log_probs)
            surr1 = ratio * adv_tensor
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_tensor
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(new_values_t, ret_tensor)
            # 最终目标 = PPO 主损失 + critic + 对手混合约束 - 熵奖励 - 公平性奖励。
            loss = (
                actor_loss
                + 0.5 * critic_loss
                - self.cfg.entropy_weight * entropy_t
                + self.cfg.mix_kl_weight * mix_t
                - 0.05 * fairness_t
            )

            self.policy_optim.zero_grad()
            loss.backward()
            self.policy_optim.step()

            actor_losses.append(float(actor_loss.item()))
            critic_losses.append(float(critic_loss.item()))
            entropy_terms.append(float(entropy_t.item()))
            mix_terms.append(float(mix_t.item()))
            fairness_terms.append(float(fairness_t.item()))

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropy_terms)),
            "mix_kl": float(np.mean(mix_terms)),
            "fairness_bonus": float(np.mean(fairness_terms)),
        }

    def _policy_distribution(
        self,
        raw_features: np.ndarray,
        aux_features: np.ndarray,
        snapshot_index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 输出的是归一化后的节点选择分布，以及该状态的 value。
        snapshot = self._snapshot(snapshot_index)
        feature_tensor = torch.tensor(raw_features, dtype=torch.float32, device=self.cfg.device)
        aux_tensor = torch.tensor(aux_features, dtype=torch.float32, device=self.cfg.device)
        node_embeddings, _ = self.encoder(feature_tensor, snapshot)
        logits, value, _ = self.policy(node_embeddings, aux_tensor)
        probs = torch.softmax(logits, dim=0)
        # 对边界节点做一次跨社区混合，增强桥接扩散能力。
        adjusted_probs = self._apply_boundary_mix(probs, aux_tensor, snapshot)
        adjusted_probs = adjusted_probs / torch.clamp(adjusted_probs.sum(), min=1e-8)
        return adjusted_probs, value

    def _apply_boundary_mix(
        self,
        probs: torch.Tensor,
        aux_features: torch.Tensor,
        snapshot: GraphSnapshot,
    ) -> torch.Tensor:
        # 边界节点若跨社区邻居整体得分更高，就通过 gate 拉高其传播倾向。
        adjusted = probs.clone()
        fairness_weight = aux_features[:, 2]
        boundary_strength = aux_features[:, 4]

        for node in np.flatnonzero(snapshot.boundary_mask):
            neighbors = snapshot.undirected_neighbors[node]
            if len(neighbors) == 0:
                continue
            cross_neighbors = neighbors[snapshot.membership[neighbors] != snapshot.membership[node]]
            if len(cross_neighbors) == 0:
                continue

            cross_idx = torch.as_tensor(cross_neighbors, dtype=torch.long, device=probs.device)
            cross_prob = probs[cross_idx].mean()
            gate = self.boundary_meta(
                probs[node].unsqueeze(0),
                cross_prob.unsqueeze(0),
                fairness_weight[node].unsqueeze(0),
                boundary_strength[node].unsqueeze(0),
            ).squeeze(0)
            adjusted[node] = (1.0 - gate) * probs[node] + gate * cross_prob
        return adjusted

    def _mix_kl_loss(self, probs: torch.Tensor, aux_features: np.ndarray) -> torch.Tensor:
        # 用一个混合 KL 在“贴近对手”和“回避对手”之间做自适应折中。
        pred_opp = torch.tensor(aux_features[:, 0], dtype=torch.float32, device=self.cfg.device)
        uncertainty = torch.tensor(aux_features[:, 1], dtype=torch.float32, device=self.cfg.device)
        pred_dist = pred_opp / torch.clamp(pred_opp.sum(), min=1e-8)
        avoid_dist = (1.0 - pred_dist)
        avoid_dist = avoid_dist / torch.clamp(avoid_dist.sum(), min=1e-8)
        gamma_t = torch.sum(pred_opp * uncertainty) / torch.clamp(pred_opp.sum(), min=1e-8)

        aggressive_kl = torch.sum(probs * (torch.log(probs + 1e-8) - torch.log(pred_dist + 1e-8)))
        avoid_kl = torch.sum(probs * (torch.log(probs + 1e-8) - torch.log(avoid_dist + 1e-8)))
        return gamma_t * aggressive_kl - (1.0 - gamma_t) * avoid_kl

    def _snapshot(self, snapshot_index: int) -> GraphSnapshot:
        return self.env.graph.snapshots[min(snapshot_index, len(self.env.graph.snapshots) - 1)]

    def _history_graph_tensor(self) -> torch.Tensor:
        history = np.stack(self.history_graphs)
        return torch.tensor(history, dtype=torch.float32, device=self.cfg.device).unsqueeze(0)

    def _history_action_tensor(self) -> torch.Tensor:
        history = np.stack(self.history_actions)
        return torch.tensor(history, dtype=torch.float32, device=self.cfg.device).unsqueeze(0)
