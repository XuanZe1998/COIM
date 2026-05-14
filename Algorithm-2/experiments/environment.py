from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import COIMConfig
from .data import DynamicGraphData, GraphSnapshot
from .metrics import fairness_deviation, normalized_reward, opinion_metrics
from .utils import allocate_integer_budget, min_max, safe_softmax


@dataclass
class StepResult:
    features: np.ndarray
    reward: float
    done: bool
    info: Dict[str, float]


class COIMEnvironment:
    """Dynamic competitive opinion propagation environment."""

    def __init__(self, graph: DynamicGraphData, cfg: COIMConfig, train: bool = True):
        self.graph = graph
        self.cfg = cfg
        self.train = train
        self.rng = np.random.default_rng(cfg.seed)
        self.num_nodes = graph.num_nodes
        self.horizon = min(cfg.horizon, graph.num_snapshots)
        self.reset()

    def reset(self) -> np.ndarray:
        self.t = 0
        self.opinions = self.graph.initial_opinions.copy().astype(np.float32)
        self.exposure = np.zeros(self.num_nodes, dtype=np.float32)
        self.agent_exposure = np.zeros(self.num_nodes, dtype=np.float32)
        self.opp_exposure = np.zeros(self.num_nodes, dtype=np.float32)
        self.selected_agent = np.zeros(self.num_nodes, dtype=bool)
        self.selected_opp = np.zeros(self.num_nodes, dtype=bool)
        self.last_agent_action = np.zeros(self.num_nodes, dtype=np.float32)
        self.last_opp_action = np.zeros(self.num_nodes, dtype=np.float32)
        self.recency_agent = np.ones(self.num_nodes, dtype=np.float32)
        self.recency_opp = np.ones(self.num_nodes, dtype=np.float32)
        return self.node_features(np.zeros(self.num_nodes, dtype=np.float32))

    def snapshot(self, step: int | None = None) -> GraphSnapshot:
        idx = self.t if step is None else step
        return self.graph.snapshots[min(idx, self.graph.num_snapshots - 1)]

    def budget_a(self) -> int:
        return min(int(self.cfg.budget), self.num_nodes)

    def budget_b(self) -> int:
        budget = self.cfg.opponent_budget if self.cfg.opponent_budget is not None else self.cfg.budget
        return min(int(budget), self.num_nodes)

    def valid_mask(self, side: str) -> np.ndarray:
        if side == "agent":
            return ~self.selected_agent
        if side == "opponent":
            return ~self.selected_opp
        raise ValueError(f"unknown side: {side}")

    def node_features(self, pred_opp: np.ndarray) -> np.ndarray:
        snapshot = self.snapshot()
        uncertainty = (1.0 - np.abs(self.opinions)).astype(np.float32)
        fair = self.node_fairness_weights()
        community_norm = snapshot.membership.astype(np.float32) / max(len(snapshot.communities) - 1, 1)
        selected_a = self.selected_agent.astype(np.float32)
        selected_b = self.selected_opp.astype(np.float32)
        pred = np.asarray(pred_opp, dtype=np.float32)
        if pred.shape[0] != self.num_nodes:
            pred = np.zeros(self.num_nodes, dtype=np.float32)
        features = np.stack(
            [
                self.opinions,
                uncertainty,
                snapshot.degree,
                snapshot.in_degree,
                snapshot.out_degree,
                snapshot.weighted_in,
                snapshot.weighted_out,
                snapshot.centrality,
                snapshot.bridge_score,
                snapshot.boundary_mask,
                snapshot.boundary_strength,
                community_norm,
                fair,
                self.exposure / (1.0 + self.exposure.max()),
                self.agent_exposure / (1.0 + self.agent_exposure.max()),
                self.opp_exposure / (1.0 + self.opp_exposure.max()),
                self.last_agent_action,
                self.last_opp_action,
                selected_a,
                selected_b,
                self.recency_agent,
                self.recency_opp,
                pred,
            ],
            axis=1,
        )
        return features.astype(np.float32)

    def node_fairness_weights(self) -> np.ndarray:
        snapshot = self.snapshot()
        positive = np.maximum(self.opinions, 0.0)
        community_unit = np.zeros(len(snapshot.communities), dtype=np.float32)
        for cid, group in enumerate(snapshot.communities):
            community_unit[cid] = float(positive[group].sum()) / max(len(group), 1)
        global_unit = float(positive.sum()) / max(self.num_nodes, 1)
        deficit = np.maximum(global_unit - community_unit, 0.0)
        deficit = min_max(deficit)
        out = np.ones(self.num_nodes, dtype=np.float32)
        if self.cfg.use_fairness:
            for cid, group in enumerate(snapshot.communities):
                out[group] += deficit[cid]
        return out

    def community_budgets(self, pred_opp: np.ndarray, side: str = "agent") -> List[int]:
        snapshot = self.snapshot()
        budget = self.budget_a() if side == "agent" else self.budget_b()
        valid = self.valid_mask(side)
        positive = np.maximum(self.opinions, 0.0)
        fair = self.node_fairness_weights()
        scores = []
        capacities = []
        for group in snapshot.communities:
            valid_group = group[valid[group]]
            capacities.append(len(valid_group))
            if len(group) == 0:
                scores.append(0.0)
                continue
            size_score = len(group) / max(self.num_nodes, 1)
            fair_score = float(fair[group].mean())
            boundary_score = float(snapshot.boundary_strength[group].mean())
            block_score = float(np.asarray(pred_opp)[group].mean()) if pred_opp is not None else 0.0
            gain_gap = 1.0 - float(positive[group].mean())
            scores.append(0.35 * size_score + 0.25 * fair_score + 0.20 * boundary_score + 0.20 * (block_score + gain_gap))
        return allocate_integer_budget(np.array(scores, dtype=np.float32), budget, capacities)

    def step(self, agent_nodes: Sequence[int], opp_nodes: Sequence[int], pred_opp: np.ndarray) -> StepResult:
        snapshot = self.snapshot()
        agent_nodes = self._sanitize_nodes(agent_nodes, "agent", self.budget_a())
        opp_nodes = self._sanitize_nodes(opp_nodes, "opponent", self.budget_b())

        prev_opinions = self.opinions.copy()
        prev_metrics = opinion_metrics(prev_opinions, snapshot)
        agent_mask = np.zeros(self.num_nodes, dtype=np.float32)
        opp_mask = np.zeros(self.num_nodes, dtype=np.float32)
        if agent_nodes:
            agent_mask[np.asarray(agent_nodes, dtype=np.int64)] = 1.0
        if opp_nodes:
            opp_mask[np.asarray(opp_nodes, dtype=np.int64)] = 1.0

        next_opinions = prev_opinions.copy()
        for node in range(self.num_nodes):
            neighbors = snapshot.in_neighbors[node]
            if len(neighbors) == 0:
                social_term = 0.0
                mean_abs_weight = 0.0
            else:
                weights = snapshot.in_weights[node]
                interactions = snapshot.in_interactions[node]
                neighbor_opinions = prev_opinions[neighbors]
                mean_abs_weight = float(np.mean(np.abs(weights)))
                eta = 1.0 + self.cfg.interaction_boost * interactions
                signed_weights = weights if self.cfg.use_signed_edges else np.abs(weights)
                weighted = float(np.sum(signed_weights * eta * neighbor_opinions))
                normalizer = float(np.sum(np.abs(signed_weights) * eta)) + 1.0e-8
                rho = self.cfg.rho0 / (1.0 + math.exp(-mean_abs_weight))
                social_term = math.tanh(rho * weighted / normalizer)

            plasticity = self.cfg.alpha0 + self.cfg.alpha1 * math.exp(-self.cfg.kappa * float(self.exposure[node]))
            plasticity = float(np.clip(plasticity, 0.03, 0.95))
            conflict_push = math.tanh(self.cfg.beta_a * agent_mask[node] - self.cfg.beta_b * opp_mask[node])
            noise = float(self.rng.normal(0.0, self.cfg.noise_std)) if self.train and self.cfg.noise_std > 0 else 0.0
            next_opinions[node] = (1.0 - plasticity) * prev_opinions[node] + plasticity * math.tanh(
                social_term + conflict_push + noise
            )

        self.opinions = np.clip(next_opinions, -1.0, 1.0).astype(np.float32)
        delta = self.opinions - prev_opinions
        self.exposure += np.maximum(agent_mask, opp_mask)
        self.agent_exposure += agent_mask
        self.opp_exposure += opp_mask
        self.selected_agent |= agent_mask.astype(bool)
        self.selected_opp |= opp_mask.astype(bool)
        self.recency_agent = np.clip(self.recency_agent + 1.0 / max(self.horizon, 1), 0.0, 1.0)
        self.recency_opp = np.clip(self.recency_opp + 1.0 / max(self.horizon, 1), 0.0, 1.0)
        self.recency_agent[agent_mask > 0] = 0.0
        self.recency_opp[opp_mask > 0] = 0.0
        self.last_agent_action = agent_mask
        self.last_opp_action = opp_mask

        reward, info = self._reward(prev_metrics, prev_opinions, delta, agent_mask, pred_opp)
        self.t += 1
        done = self.t >= self.horizon
        return StepResult(self.node_features(pred_opp), reward, done, info)

    def simulate_fixed_seeds(
        self,
        seed_nodes: Sequence[int],
        opponent_nodes: Sequence[int] | None = None,
        record_time_curve: bool = False,
    ) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        self.reset()
        seed_nodes = sorted(set(int(node) for node in seed_nodes if 0 <= int(node) < self.num_nodes))
        opponent_nodes = sorted(set(int(node) for node in (opponent_nodes or []) if 0 <= int(node) < self.num_nodes))
        active_a = np.zeros(self.num_nodes, dtype=np.float32)
        active_b = np.zeros(self.num_nodes, dtype=np.float32)
        if seed_nodes:
            active_a[np.asarray(seed_nodes, dtype=np.int64)] = 1.0
            self.opinions[np.asarray(seed_nodes, dtype=np.int64)] = np.tanh(
                self.opinions[np.asarray(seed_nodes, dtype=np.int64)] + self.cfg.beta_a
            )
        if opponent_nodes:
            active_b[np.asarray(opponent_nodes, dtype=np.int64)] = 1.0
            self.opinions[np.asarray(opponent_nodes, dtype=np.int64)] = np.tanh(
                self.opinions[np.asarray(opponent_nodes, dtype=np.int64)] - self.cfg.beta_b
            )
        timeline: List[Dict[str, float]] = []
        stability_values: List[float] = []
        if record_time_curve:
            timeline.append({"step": 0, "stability": 0.0, **opinion_metrics(self.opinions, self.snapshot(0), active_a)})

        for step in range(self.horizon):
            snapshot = self.snapshot(step)
            prev = self.opinions.copy()
            nxt = prev.copy()
            next_active_a = active_a.copy()
            next_active_b = active_b.copy()
            for node in range(self.num_nodes):
                neighbors = snapshot.in_neighbors[node]
                if len(neighbors) == 0:
                    continue
                weights = snapshot.in_weights[node]
                interactions = snapshot.in_interactions[node]
                active_neighbor = (active_a[neighbors] + active_b[neighbors]) > 0
                if not np.any(active_neighbor):
                    continue
                nbs = neighbors[active_neighbor]
                signed_weights = weights[active_neighbor] if self.cfg.use_signed_edges else np.abs(weights[active_neighbor])
                eta = 1.0 + self.cfg.interaction_boost * interactions[active_neighbor]
                influence = float(np.sum(signed_weights * eta * prev[nbs]))
                normalizer = float(np.sum(np.abs(signed_weights) * eta)) + 1.0e-8
                social = math.tanh(self.cfg.rho0 * influence / normalizer)
                plasticity = self.cfg.alpha0 + self.cfg.alpha1 * math.exp(-self.cfg.kappa * float(self.exposure[node]))
                plasticity = float(np.clip(plasticity, 0.03, 0.95))
                nxt[node] = (1.0 - plasticity) * prev[node] + plasticity * math.tanh(social)
                if active_a[neighbors].sum() >= active_b[neighbors].sum():
                    next_active_a[node] = 1.0
                else:
                    next_active_b[node] = 1.0
            self.opinions = np.clip(nxt, -1.0, 1.0).astype(np.float32)
            stability = float(np.mean((self.opinions - prev) ** 2))
            stability_values.append(stability)
            active_a, active_b = next_active_a, next_active_b
            if record_time_curve:
                timeline.append({"step": step + 1, "stability": stability, **opinion_metrics(self.opinions, snapshot, active_a)})

        final = opinion_metrics(self.opinions, self.snapshot(self.horizon - 1), active_a)
        final["seed_count"] = float(len(seed_nodes))
        final["opponent_seed_count"] = float(len(opponent_nodes))
        final["avg_stability"] = float(np.mean(stability_values)) if stability_values else 0.0
        final["final_stability"] = float(stability_values[-1]) if stability_values else 0.0
        final.update(self._seed_set_metrics(seed_nodes))
        return final, timeline

    def opponent_action(self, pred_opp: np.ndarray, strategy: str | None = None) -> List[int]:
        strategy = strategy or self.cfg.opponent_strategy
        valid = self.valid_mask("opponent")
        budget = min(self.budget_b(), int(valid.sum()))
        if budget <= 0:
            return []
        snapshot = self.snapshot()
        uncertainty = 1.0 - np.abs(self.opinions)
        if strategy == "random":
            probs = valid.astype(np.float64) / max(float(valid.sum()), 1.0)
            return sorted(self.rng.choice(self.num_nodes, size=budget, replace=False, p=probs).tolist())
        if strategy == "degree":
            scores = snapshot.degree + 0.2 * uncertainty
        elif strategy == "pagerank":
            scores = snapshot.centrality + 0.2 * uncertainty
        elif strategy == "greedy":
            scores = snapshot.centrality * (1.0 + uncertainty) + np.maximum(self.opinions, 0.0)
        elif strategy == "learned":
            scores = pred_opp + 0.25 * snapshot.centrality + 0.10 * uncertainty
        else:
            scores = (
                0.35 * pred_opp
                + 0.30 * snapshot.centrality
                + 0.20 * uncertainty
                + 0.15 * snapshot.bridge_score
                - 0.10 * self.agent_exposure / (1.0 + self.agent_exposure.max())
            )
        scores = np.asarray(scores, dtype=np.float64)
        scores[~valid] = -np.inf
        idx = np.argpartition(-scores, budget - 1)[:budget]
        return sorted(idx.tolist())

    def _reward(
        self,
        prev_metrics: Dict[str, float],
        prev_opinions: np.ndarray,
        delta: np.ndarray,
        agent_mask: np.ndarray,
        pred_opp: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        snapshot = self.snapshot()
        current = opinion_metrics(self.opinions, snapshot)
        pos_delta = current["positive_score"] - prev_metrics["positive_score"]
        neg_delta = current["negative_score"] - prev_metrics["negative_score"]
        r_comp = normalized_reward(pos_delta - self.cfg.eta_b * neg_delta, max(self.num_nodes / 8.0, 1.0))
        block_raw = float((agent_mask * pred_opp * snapshot.centrality * (1.0 - np.abs(prev_opinions))).sum())
        r_block = normalized_reward(block_raw, max(self.budget_a() / 6.0, 1.0))
        fair = fairness_deviation(self.opinions, snapshot)
        r_fair = -float(np.clip(fair, 0.0, 1.0))
        r_stab = -normalized_reward(float(np.mean(delta * delta)), 0.02)
        r_cost = len(np.flatnonzero(agent_mask)) / max(self.budget_a(), 1)
        reward = (
            self.cfg.reward_competition * r_comp
            + self.cfg.reward_block * r_block
            + (self.cfg.reward_fairness * r_fair if self.cfg.use_fairness else 0.0)
            + self.cfg.reward_stability * r_stab
            - self.cfg.reward_cost * r_cost
        )
        info = {
            **current,
            "r_comp": r_comp,
            "r_block": r_block,
            "r_fair": r_fair,
            "r_stab": r_stab,
            "r_cost": r_cost,
            "reward": float(reward),
            "selected_agent": float(agent_mask.sum()),
        }
        return float(reward), info

    def _sanitize_nodes(self, nodes: Sequence[int], side: str, budget: int) -> List[int]:
        valid = self.valid_mask(side)
        out: List[int] = []
        seen = set()
        for node in nodes:
            node_i = int(node)
            if node_i in seen or node_i < 0 or node_i >= self.num_nodes or not valid[node_i]:
                continue
            out.append(node_i)
            seen.add(node_i)
            if len(out) >= budget:
                break
        return out

    def _seed_set_metrics(self, seed_nodes: Sequence[int]) -> Dict[str, float]:
        snapshot = self.snapshot(0)
        seeds = np.array(sorted(set(int(node) for node in seed_nodes if 0 <= int(node) < self.num_nodes)), dtype=np.int64)
        if seeds.size == 0:
            return {
                "community_coverage": 0.0,
                "boundary_seed_ratio": 0.0,
                "mean_seed_centrality": 0.0,
                "mean_seed_bridge_score": 0.0,
                "mean_seed_boundary_strength": 0.0,
            }
        selected_communities = np.unique(snapshot.membership[seeds])
        return {
            "community_coverage": float(len(selected_communities) / max(len(snapshot.communities), 1)),
            "boundary_seed_ratio": float(snapshot.boundary_mask[seeds].mean()),
            "mean_seed_centrality": float(snapshot.centrality[seeds].mean()),
            "mean_seed_bridge_score": float(snapshot.bridge_score[seeds].mean()),
            "mean_seed_boundary_strength": float(snapshot.boundary_strength[seeds].mean()),
        }
