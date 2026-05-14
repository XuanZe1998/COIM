from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

from coim.config import Config
from coim.data.graph_data import DynamicGraphData, GraphSnapshot


class COIMEnv:
    def __init__(self, graph_data: DynamicGraphData, cfg: Config):
        # 环境维护当前时刻的节点意见、曝光历史与动态图快照。
        self.graph = graph_data
        self.cfg = cfg
        self.num_nodes = graph_data.num_nodes
        self.episode_len = min(cfg.episode_len, len(graph_data.snapshots))
        self.reset()

    def reset(self) -> np.ndarray:
        # 每个 episode 从数据集估计得到的初始意见重新开始。
        self.t = 0
        self.opinions = self.graph.initial_opinions.copy()
        self.volatility = np.zeros(self.num_nodes, dtype=np.float32)
        self.agent_exposure = np.zeros(self.num_nodes, dtype=np.float32)
        self.opp_exposure = np.zeros(self.num_nodes, dtype=np.float32)
        self.last_agent_action = np.zeros(self.num_nodes, dtype=np.float32)
        self.last_opp_action = np.zeros(self.num_nodes, dtype=np.float32)
        return self.get_raw_features()

    def current_snapshot(self) -> GraphSnapshot:
        return self.graph.snapshots[min(self.t, len(self.graph.snapshots) - 1)]

    def get_raw_features(self) -> np.ndarray:
        # 原始特征同时包含意见、结构、曝光和不确定性。
        snapshot = self.current_snapshot()
        uncertainty = 1.0 - np.abs(self.opinions)
        return np.stack(
            [
                self.opinions,
                snapshot.degrees,
                snapshot.centrality,
                self.volatility,
                self.agent_exposure,
                self.opp_exposure,
                self.last_agent_action,
                self.last_opp_action,
                uncertainty.astype(np.float32),
                snapshot.interaction_strength,
            ],
            axis=1,
        ).astype(np.float32)

    def build_policy_aux(self, pred_opp: np.ndarray) -> np.ndarray:
        # 策略网络的辅助输入：对手预测、不确定性、公平性权重、边界信息。
        snapshot = self.current_snapshot()
        uncertainty = (1.0 - np.abs(self.opinions)).astype(np.float32)
        fairness_weights = self.node_fairness_weights()
        return np.stack(
            [
                pred_opp.astype(np.float32),
                uncertainty,
                fairness_weights,
                snapshot.boundary_mask,
                snapshot.boundary_strength,
            ],
            axis=1,
        ).astype(np.float32)

    def node_fairness_weights(self) -> np.ndarray:
        # 若某社区当前获得的正向意见份额偏低，就提升该社区节点的重要性。
        snapshot = self.current_snapshot()
        community_positive = np.zeros(len(snapshot.communities), dtype=np.float32)
        node_positive = np.maximum(self.opinions, 0.0)
        for cid, group in enumerate(snapshot.communities):
            community_positive[cid] = float(node_positive[group].sum())

        total_positive = max(float(community_positive.sum()), 1e-6)
        actual_share = community_positive / total_positive
        fairness_gap = np.maximum(snapshot.size_shares - actual_share, 0.0)
        fairness_gap = fairness_gap / max(float(fairness_gap.max()), 1.0)

        weights = np.ones(self.num_nodes, dtype=np.float32)
        for cid, group in enumerate(snapshot.communities):
            weights[group] += self.cfg.fairness_bonus_scale * fairness_gap[cid]
        return weights

    def community_budget(self) -> List[int]:
        # 先把总预算分配到社区，再在社区内选节点。
        # 分配依据综合考虑：社区规模、桥接性、不确定性和公平性缺口。
        snapshot = self.current_snapshot()
        size_scores = snapshot.size_shares.copy()
        bridge_scores = np.zeros(len(snapshot.communities), dtype=np.float32)
        uncertainty_scores = np.zeros(len(snapshot.communities), dtype=np.float32)
        fairness_scores = np.zeros(len(snapshot.communities), dtype=np.float32)
        positive_opinions = np.maximum(self.opinions, 0.0)

        community_positive = np.zeros(len(snapshot.communities), dtype=np.float32)
        for cid, group in enumerate(snapshot.communities):
            bridge_scores[cid] = float(snapshot.boundary_strength[group].mean()) if len(group) else 0.0
            uncertainty_scores[cid] = float((1.0 - np.abs(self.opinions[group])).mean()) if len(group) else 0.0
            community_positive[cid] = float(positive_opinions[group].sum())

        total_positive = max(float(community_positive.sum()), 1e-6)
        actual_share = community_positive / total_positive
        fairness_scores = snapshot.size_shares / (actual_share + 1e-6)

        priority = (
            0.35 * _normalize(size_scores)
            + 0.25 * _normalize(bridge_scores)
            + 0.20 * _normalize(uncertainty_scores)
            + 0.20 * _normalize(fairness_scores)
        )
        raw_budget = priority / max(float(priority.sum()), 1e-6) * self.cfg.budget
        budgets = np.floor(raw_budget).astype(np.int32)
        remain = self.cfg.budget - int(budgets.sum())
        if remain > 0:
            order = np.argsort(-(raw_budget - budgets))
            budgets[order[:remain]] += 1
        return budgets.tolist()

    def step(
        self,
        agent_nodes: Sequence[int],
        opp_nodes: Sequence[int],
        pred_opp: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, Dict[str, float]]:
        # 训练环境中的一步：
        # 1. 双方各自选择一批节点施加直接影响；
        # 2. 节点根据邻居意见和直接推动更新自身观点；
        # 3. 返回多目标奖励。
        snapshot = self.current_snapshot()
        self.t += 1

        agent_mask = np.zeros(self.num_nodes, dtype=np.float32)
        opp_mask = np.zeros(self.num_nodes, dtype=np.float32)
        agent_mask[list(agent_nodes)] = 1.0
        opp_mask[list(opp_nodes)] = 1.0

        prev_opinions = self.opinions.copy()
        next_opinions = prev_opinions.copy()

        for node in range(self.num_nodes):
            neighbors = snapshot.in_neighbors[node]
            if len(neighbors):
                # 信任衰减：邻居意见与自身差距越大，影响越弱。
                neighbor_opinions = prev_opinions[neighbors]
                weights = snapshot.in_weights[node]
                interactions = snapshot.in_interactions[node]
                eta = np.exp(-self.cfg.trust_rho * np.abs(neighbor_opinions - prev_opinions[node]))
                eta *= 1.0 + self.cfg.interaction_boost * interactions
                weighted_sum = float(np.sum(weights * eta * neighbor_opinions))
                normalizer = float(np.sum(np.abs(weights) * eta)) + 1e-6
                social_term = weighted_sum / normalizer
            else:
                social_term = float(prev_opinions[node])

            # 易塑性越高，节点越容易被当前社会项和直接推动改变。
            plasticity = self.cfg.plasticity_base + self.cfg.plasticity_scale * (1.0 - abs(prev_opinions[node]))
            plasticity = float(np.clip(plasticity, 0.05, 0.95))
            direct_push = self.cfg.agent_push * agent_mask[node] - self.cfg.opp_push * opp_mask[node]
            next_opinions[node] = (1.0 - plasticity) * prev_opinions[node] + plasticity * math.tanh(
                social_term + direct_push
            )

        self.opinions = np.clip(next_opinions, -1.0, 1.0).astype(np.float32)
        delta = np.abs(self.opinions - prev_opinions)
        self.volatility = (0.6 * self.volatility + 0.4 * delta).astype(np.float32)
        self.agent_exposure = (self.cfg.exposure_decay * self.agent_exposure + agent_mask).astype(np.float32)
        self.opp_exposure = (self.cfg.exposure_decay * self.opp_exposure + opp_mask).astype(np.float32)
        self.last_agent_action = agent_mask
        self.last_opp_action = opp_mask

        # 竞争奖励：鼓励最终正向意见更大、负向意见更小。
        positive_gain = float(np.maximum(self.opinions, 0.0).sum())
        negative_gain = float(np.maximum(-self.opinions, 0.0).sum())
        competitive_reward = positive_gain - negative_gain

        # 阻击奖励：优先覆盖对手可能下手且当前不确定性高的关键节点。
        uncertainty = 1.0 - np.abs(prev_opinions)
        block_reward = float((pred_opp * uncertainty * snapshot.centrality * agent_mask).sum())
        # 公平性与稳定性是辅助约束，避免资源过度集中和全局震荡过大。
        fairness_deviation = self._fairness_deviation()
        fairness_reward = -fairness_deviation
        stable_reward = -float((delta * (1.0 - agent_mask)).mean())
        cost_penalty = len(agent_nodes) / max(self.cfg.budget, 1)

        reward = (
            competitive_reward
            + self.cfg.block_weight * block_reward
            + self.cfg.fairness_weight * fairness_reward
            + self.cfg.stability_weight * stable_reward
            - self.cfg.cost_weight * cost_penalty
        )

        done = self.t >= self.episode_len
        info = {
            "competitive_reward": competitive_reward,
            "block_reward": block_reward,
            "fairness_deviation": fairness_deviation,
            "stability_reward": stable_reward,
            "positive_gain": positive_gain,
            "negative_gain": negative_gain,
        }
        return self.get_raw_features(), reward, done, info

    def _fairness_deviation(self) -> float:
        # 社区实际正向份额与社区规模份额的偏离程度。
        snapshot = self.current_snapshot()
        community_positive = np.zeros(len(snapshot.communities), dtype=np.float32)
        positive_opinions = np.maximum(self.opinions, 0.0)
        for cid, group in enumerate(snapshot.communities):
            community_positive[cid] = float(positive_opinions[group].sum())
        total_positive = max(float(community_positive.sum()), 1e-6)
        actual_share = community_positive / total_positive
        return float(np.abs(actual_share - snapshot.size_shares).sum())

    def simulate_seed_diffusion(
        self,
        seed_nodes: Sequence[int],
        record_time_curve: bool = False,
    ) -> tuple[Dict[str, float], List[Dict[str, float]]]:
        # 真实数据集评估逻辑：
        # 1. 先固定选出一批种子节点；
        # 2. 只让被激活节点继续扩散；
        # 3. 最终只统计激活节点的意见总得分。
        self.reset()
        seed_idx = np.array(sorted(set(int(node) for node in seed_nodes)), dtype=np.int32)
        activated_mask = np.zeros(self.num_nodes, dtype=np.float32)
        seed_mask = np.zeros(self.num_nodes, dtype=np.float32)
        if len(seed_idx):
            activated_mask[seed_idx] = 1.0
            seed_mask[seed_idx] = 1.0
            # 种子在初始时刻先受到一次正向推动。
            self.opinions[seed_idx] = np.tanh(self.opinions[seed_idx] + self.cfg.agent_push).astype(np.float32)

        timeline: List[Dict[str, float]] = []
        if record_time_curve:
            timeline.append(self._activated_score_row(step=0, activated_mask=activated_mask))

        for step in range(self.episode_len):
            snapshot = self.graph.snapshots[min(step, len(self.graph.snapshots) - 1)]
            prev_opinions = self.opinions.copy()
            next_opinions = prev_opinions.copy()
            next_activated = activated_mask.copy()

            for node in range(self.num_nodes):
                neighbors = snapshot.in_neighbors[node]
                if len(neighbors) == 0:
                    continue

                # 只有已激活邻居才能把影响继续传播出去。
                active_neighbors = neighbors[activated_mask[neighbors] > 0.0]
                if len(active_neighbors) == 0:
                    continue

                if activated_mask[node] <= 0.0:
                    # 只要本轮接收到已激活邻居的影响，就视为被激活。
                    next_activated[node] = 1.0

                weights = snapshot.in_weights[node][activated_mask[neighbors] > 0.0]
                interactions = snapshot.in_interactions[node][activated_mask[neighbors] > 0.0]
                neighbor_opinions = prev_opinions[active_neighbors]
                eta = np.exp(-self.cfg.trust_rho * np.abs(neighbor_opinions - prev_opinions[node]))
                eta *= 1.0 + self.cfg.interaction_boost * interactions
                weighted_sum = float(np.sum(weights * eta * neighbor_opinions))
                normalizer = float(np.sum(np.abs(weights) * eta)) + 1e-6
                social_term = weighted_sum / normalizer
                plasticity = self.cfg.plasticity_base + self.cfg.plasticity_scale * (1.0 - abs(prev_opinions[node]))
                plasticity = float(np.clip(plasticity, 0.05, 0.95))
                next_opinions[node] = (1.0 - plasticity) * prev_opinions[node] + plasticity * math.tanh(social_term)

            self.opinions = np.clip(next_opinions, -1.0, 1.0).astype(np.float32)
            activated_mask = next_activated

            if record_time_curve:
                timeline.append(self._activated_score_row(step=step + 1, activated_mask=activated_mask))

        summary = self._activated_score_row(step=self.episode_len, activated_mask=activated_mask)
        summary["activated_nodes"] = float(activated_mask.sum())
        summary["seed_nodes"] = float(seed_mask.sum())
        return summary, timeline

    def _activated_score_row(self, step: int, activated_mask: np.ndarray) -> Dict[str, float]:
        # 评估时只统计已激活节点，不把未激活节点计入总分。
        active_opinions = self.opinions[activated_mask > 0.0]
        if len(active_opinions) == 0:
            positive = 0.0
            negative = 0.0
            total = 0.0
            mean = 0.0
        else:
            positive = float(np.maximum(active_opinions, 0.0).sum())
            negative = float(np.maximum(-active_opinions, 0.0).sum())
            total = positive - negative
            mean = float(active_opinions.mean())
        return {
            "step": float(step),
            "positive_score": positive,
            "negative_score": negative,
            "total_opinion_score": total,
            "mean_opinion": mean,
            "activated_nodes": float(activated_mask.sum()),
        }


def _normalize(values: np.ndarray) -> np.ndarray:
    # 简单 min-max 归一化；若全相等则返回全 1。
    vmax = float(values.max()) if len(values) else 0.0
    vmin = float(values.min()) if len(values) else 0.0
    if math.isclose(vmax, vmin):
        return np.ones_like(values, dtype=np.float32)
    return (values - vmin) / (vmax - vmin + 1e-6)
