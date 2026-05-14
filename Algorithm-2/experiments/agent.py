from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import COIMConfig
from .environment import COIMEnvironment
from .metrics import sep_quality
from .models import PolicyValueCBCNet, SEPPredictor, SignedGraphEncoder, masked_softmax
from .utils import min_max, safe_softmax, set_seed


_REFINEMENT_CACHE: Dict[tuple, List[int]] = {}


@dataclass
class Transition:
    features: np.ndarray
    pred_opp: np.ndarray
    snapshot_index: int
    action_nodes: List[int]
    old_log_prob: float
    reward: float
    done: bool
    value: float
    entropy: float
    valid_mask: np.ndarray


class PEPPOSEPCBCAgent:
    def __init__(self, env: COIMEnvironment, cfg: COIMConfig):
        self.env = env
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        feature_dim = env.node_features(np.zeros(env.num_nodes, dtype=np.float32)).shape[1]
        self.encoder = SignedGraphEncoder(feature_dim, cfg.hidden_dim, cfg.graph_layers).to(self.device)
        self.sep = SEPPredictor(
            env.num_nodes,
            cfg.hidden_dim,
            cfg.hidden_dim,
            cfg.transformer_heads,
            cfg.transformer_layers,
        ).to(self.device)
        self.policy = PolicyValueCBCNet(cfg.hidden_dim, feature_dim, cfg.hidden_dim).to(self.device)
        self.policy_optim = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.policy.parameters()),
            lr=cfg.policy_lr,
            weight_decay=cfg.weight_decay,
        )
        self.sep_optim = torch.optim.AdamW(self.sep.parameters(), lr=cfg.sep_lr, weight_decay=cfg.weight_decay)
        self.history_graphs: Deque[np.ndarray] = deque(maxlen=cfg.history_len)
        self.history_actions: Deque[np.ndarray] = deque(maxlen=cfg.history_len)
        self.prev_sep_prob: torch.Tensor | None = None
        self.rng = np.random.default_rng(cfg.seed)
        self.init_history()

    def init_history(self) -> None:
        self.history_graphs.clear()
        self.history_actions.clear()
        for _ in range(self.cfg.history_len):
            self.history_graphs.append(np.zeros(self.cfg.hidden_dim, dtype=np.float32))
            self.history_actions.append(np.zeros(self.env.num_nodes, dtype=np.float32))
        self.prev_sep_prob = None

    def predict_opponent(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        features = self.env.node_features(np.zeros(self.env.num_nodes, dtype=np.float32))
        snapshot = self.env.snapshot()
        with torch.no_grad():
            feat_t = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            node_emb, graph_emb = self.encoder(feat_t, snapshot)
            if self.cfg.use_sep:
                logits = self.sep(self._history_graph_tensor(), self._history_action_tensor(), node_emb.unsqueeze(0)).squeeze(0)
                prob = torch.softmax(logits, dim=-1)
            else:
                heuristic = feat_t[:, 7] + feat_t[:, 1] + feat_t[:, 8]
                prob = torch.softmax(heuristic, dim=-1)
        return prob.cpu().numpy().astype(np.float32), graph_emb.cpu().numpy().astype(np.float32), features

    def select_action(
        self, pred_opp: np.ndarray, train: bool = True
    ) -> Tuple[List[int], float, float, float, np.ndarray, np.ndarray]:
        features = self.env.node_features(pred_opp)
        valid = self.env.valid_mask("agent").copy()
        probs, value, _, _ = self._policy_distribution(features, self.env.t, "agent", valid)
        probs_np = probs.detach().cpu().numpy()
        budget = min(self.env.budget_a(), int(valid.sum()))
        if budget <= 0:
            return [], 0.0, float(value.item()), 0.0, features, valid
        candidate_scores = self._candidate_scores(probs_np, features, pred_opp, valid)
        if self.cfg.use_community_decomposition:
            selected = self._community_select(candidate_scores, pred_opp, valid, budget, train)
        else:
            selected = self._global_select(candidate_scores, valid, budget, train)
        selected_t = torch.as_tensor(selected, dtype=torch.long, device=self.device)
        log_prob = torch.log(probs[selected_t] + 1.0e-8).sum() if selected else torch.tensor(0.0, device=self.device)
        entropy = -(probs * torch.log(probs + 1.0e-8)).sum()
        return selected, float(log_prob.item()), float(value.item()), float(entropy.item()), features, valid

    def update_sep(self, target_mask: np.ndarray, features_without_pred: np.ndarray, snapshot_index: int) -> Dict[str, float]:
        snapshot = self.env.graph.snapshots[min(snapshot_index, self.env.graph.num_snapshots - 1)]
        feat_t = torch.as_tensor(features_without_pred, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            node_emb, _ = self.encoder(feat_t, snapshot)
        logits = self.sep(self._history_graph_tensor(), self._history_action_tensor(), node_emb.unsqueeze(0)).squeeze(0)
        target = torch.as_tensor(target_mask, dtype=torch.float32, device=self.device)
        prob = torch.softmax(logits, dim=-1)
        target_dist = target / torch.clamp(target.sum(), min=1.0)
        ce = -(target_dist * torch.log(prob + 1.0e-8)).sum()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        rank = self._rank_loss(prob, target)
        smooth = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        if self.prev_sep_prob is not None:
            smooth = F.mse_loss(prob, self.prev_sep_prob)
        loss = bce + ce + self.cfg.sep_rank_weight * rank + self.cfg.sep_smooth_weight * smooth
        self.sep_optim.zero_grad()
        loss.backward()
        self.sep_optim.step()
        self.prev_sep_prob = prob.detach()
        quality = sep_quality(prob.detach().cpu().numpy(), target_mask, self.env.budget_b())
        return {
            "sep_loss": float(loss.item()),
            "sep_bce": float(bce.item()),
            "sep_ce": float(ce.item()),
            "sep_rank": float(rank.item()),
            "sep_smooth": float(smooth.item()),
            **quality,
        }

    def append_history(self, graph_embedding: np.ndarray, opp_mask: np.ndarray) -> None:
        self.history_graphs.append(graph_embedding.astype(np.float32))
        self.history_actions.append(opp_mask.astype(np.float32))

    def update_policy(self, trajectory: Sequence[Transition]) -> Dict[str, float]:
        if not trajectory:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "mix_kl": 0.0, "meta_loss": 0.0}
        rewards = [item.reward for item in trajectory]
        values = [item.value for item in trajectory] + [0.0]
        dones = [item.done for item in trajectory]
        advantages = []
        gae = 0.0
        for idx in reversed(range(len(trajectory))):
            mask = 0.0 if dones[idx] else 1.0
            delta = rewards[idx] + self.cfg.gamma * values[idx + 1] * mask - values[idx]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1.0e-8)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        old_log_t = torch.as_tensor([item.old_log_prob for item in trajectory], dtype=torch.float32, device=self.device)

        actor_losses: List[float] = []
        critic_losses: List[float] = []
        entropy_terms: List[float] = []
        mix_terms: List[float] = []
        meta_terms: List[float] = []
        for _ in range(self.cfg.ppo_epochs):
            new_log_probs = []
            new_values = []
            entropies = []
            mix_kls = []
            meta_losses = []
            fair_terms = []
            for item in trajectory:
                probs, value, cbc_delta, fused = self._policy_distribution(
                    item.features, item.snapshot_index, "agent", item.valid_mask
                )
                selected = torch.as_tensor(item.action_nodes, dtype=torch.long, device=self.device)
                new_log_probs.append(torch.log(probs[selected] + 1.0e-8).sum())
                new_values.append(value)
                entropies.append(-(probs * torch.log(probs + 1.0e-8)).sum())
                mix_kls.append(self._mix_kl(probs, item.pred_opp, item.features))
                meta_losses.append(self._meta_loss(cbc_delta, item.features))
                if len(item.action_nodes):
                    fair_terms.append(torch.as_tensor(item.features[item.action_nodes, 12], dtype=torch.float32, device=self.device).mean())
                else:
                    fair_terms.append(torch.tensor(0.0, dtype=torch.float32, device=self.device))

            log_t = torch.stack(new_log_probs)
            val_t = torch.stack(new_values)
            entropy_t = torch.stack(entropies).mean()
            mix_t = torch.stack(mix_kls).mean()
            meta_t = torch.stack(meta_losses).mean()
            fair_t = torch.stack(fair_terms).mean()
            ratio = torch.exp(log_t - old_log_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(val_t, ret_t)
            loss = (
                actor_loss
                + self.cfg.value_loss_weight * critic_loss
                - self.cfg.entropy_weight * entropy_t
                + (self.cfg.mix_kl_weight * mix_t if self.cfg.use_mix_kl else 0.0)
                + (self.cfg.meta_loss_weight * meta_t if self.cfg.use_cbc else 0.0)
                - (self.cfg.fairness_policy_weight * fair_t if self.cfg.use_fairness else 0.0)
            )
            self.policy_optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.encoder.parameters()) + list(self.policy.parameters()), 2.0)
            self.policy_optim.step()

            actor_losses.append(float(actor_loss.item()))
            critic_losses.append(float(critic_loss.item()))
            entropy_terms.append(float(entropy_t.item()))
            mix_terms.append(float(mix_t.item()))
            meta_terms.append(float(meta_t.item()))

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropy_terms)),
            "mix_kl": float(np.mean(mix_terms)),
            "meta_loss": float(np.mean(meta_terms)),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "sep": self.sep.state_dict(),
                "policy": self.policy.state_dict(),
                "config": self.cfg.to_dict(),
            },
            path,
        )

    def _policy_distribution(
        self,
        features: np.ndarray,
        snapshot_index: int,
        side: str,
        valid_override: np.ndarray | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        snapshot = self.env.graph.snapshots[min(snapshot_index, self.env.graph.num_snapshots - 1)]
        feat_t = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        node_emb, graph_emb = self.encoder(feat_t, snapshot)
        logits, value, cbc_delta, fused = self.policy(node_emb, graph_emb, feat_t)
        if self.cfg.use_cbc:
            boundary = feat_t[:, 9]
            logits = logits + self.cfg.cbc_lambda * boundary * torch.tanh(cbc_delta)
        valid_np = self.env.valid_mask(side) if valid_override is None else valid_override
        valid = torch.as_tensor(valid_np, dtype=torch.bool, device=self.device)
        probs = masked_softmax(logits, valid)
        return probs, value, cbc_delta, fused

    def _community_select(
        self,
        scores: np.ndarray,
        pred_opp: np.ndarray,
        valid: np.ndarray,
        budget: int,
        train: bool,
    ) -> List[int]:
        snapshot = self.env.snapshot()
        budgets = self.env.community_budgets(pred_opp, side="agent")
        selected: List[int] = []
        selected_set = set()
        for cid, group in enumerate(snapshot.communities):
            local_budget = min(budgets[cid] if cid < len(budgets) else 0, budget - len(selected))
            candidates = [int(node) for node in group if valid[int(node)] and int(node) not in selected_set]
            if local_budget <= 0 or not candidates:
                continue
            chosen = self._choose_candidates(scores, candidates, local_budget, train)
            selected.extend(chosen)
            selected_set.update(chosen)
        if len(selected) < budget:
            candidates = [idx for idx in np.flatnonzero(valid).tolist() if idx not in selected_set]
            selected.extend(self._choose_candidates(scores, candidates, budget - len(selected), train))
        return sorted(selected[:budget])

    def _global_select(self, scores: np.ndarray, valid: np.ndarray, budget: int, train: bool) -> List[int]:
        candidates = np.flatnonzero(valid).tolist()
        return sorted(self._choose_candidates(scores, candidates, budget, train))

    def _choose_candidates(self, scores: np.ndarray, candidates: Sequence[int], budget: int, train: bool) -> List[int]:
        budget = min(int(budget), len(candidates))
        if budget <= 0:
            return []
        cand = np.asarray(candidates, dtype=np.int64)
        local_scores = np.maximum(scores[cand].astype(np.float64), 0.0)
        if train and self.cfg.stochastic_training and np.any(local_scores > 0):
            sample_prob = safe_softmax(local_scores)
            return self.rng.choice(cand, size=budget, replace=False, p=sample_prob).astype(int).tolist()
        return self._diverse_greedy_select(cand, local_scores, budget)

    def _candidate_scores(
        self,
        probs: np.ndarray,
        features: np.ndarray,
        pred_opp: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        pred = np.asarray(pred_opp, dtype=np.float32)
        if pred.shape[0] != self.env.num_nodes:
            pred = np.zeros(self.env.num_nodes, dtype=np.float32)
        prob_score = min_max(probs)
        centrality = min_max(features[:, 7])
        bridge = min_max(features[:, 8])
        boundary = 0.5 * np.maximum(features[:, 9], 0.0) + 0.5 * min_max(features[:, 10])
        uncertainty = np.clip(features[:, 1], 0.0, 1.0)
        fairness = min_max(features[:, 12])
        opp_score = min_max(pred)
        score = (
            self.cfg.policy_score_prob_weight * prob_score
            + self.cfg.policy_score_centrality_weight * centrality
            + self.cfg.policy_score_bridge_weight * bridge
            + self.cfg.policy_score_boundary_weight * boundary
            + self.cfg.policy_score_uncertainty_weight * uncertainty
            + self.cfg.policy_score_fairness_weight * fairness
            + self.cfg.policy_score_opponent_weight * opp_score
        ).astype(np.float32)
        score[~valid] = -1.0
        return score

    def _diverse_greedy_select(self, candidates: np.ndarray, base_scores: np.ndarray, budget: int) -> List[int]:
        membership = self.env.snapshot().membership
        boundary_mask = self.env.snapshot().boundary_mask
        selected: List[int] = []
        selected_set = set()
        community_counts: Dict[int, int] = {}
        for _ in range(budget):
            best_node = None
            best_score = -np.inf
            for node, base_score in zip(candidates.tolist(), base_scores.tolist()):
                if node in selected_set:
                    continue
                cid = int(membership[node])
                redundancy = community_counts.get(cid, 0)
                penalty = self.cfg.policy_community_penalty * redundancy
                bonus = self.cfg.policy_boundary_bonus * float(boundary_mask[node])
                adjusted = float(base_score) - penalty + bonus
                if adjusted > best_score:
                    best_score = adjusted
                    best_node = int(node)
            if best_node is None:
                break
            selected.append(best_node)
            selected_set.add(best_node)
            cid = int(membership[best_node])
            community_counts[cid] = community_counts.get(cid, 0) + 1
        return selected

    def _rank_loss(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pos = prob[target > 0.5]
        neg = prob[target <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        top_neg = torch.topk(neg, k=min(pos.numel(), neg.numel())).values
        return torch.relu(1.0 - pos.mean() + top_neg.mean())

    def _mix_kl(self, probs: torch.Tensor, pred_opp: np.ndarray, features: np.ndarray) -> torch.Tensor:
        if not self.cfg.use_mix_kl:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        pred = torch.as_tensor(pred_opp, dtype=torch.float32, device=self.device)
        centrality = torch.as_tensor(features[:, 7], dtype=torch.float32, device=self.device)
        uncertainty = torch.as_tensor(features[:, 1], dtype=torch.float32, device=self.device)
        block_prior = pred * (centrality + 0.1) * (uncertainty + 0.1)
        block_prior = block_prior / torch.clamp(block_prior.sum(), min=1.0e-8)
        mix = (1.0 - self.cfg.mix_mu) * probs.detach() + self.cfg.mix_mu * block_prior
        mix = mix / torch.clamp(mix.sum(), min=1.0e-8)
        return torch.sum(probs * (torch.log(probs + 1.0e-8) - torch.log(mix + 1.0e-8)))

    def _meta_loss(self, cbc_delta: torch.Tensor, features: np.ndarray) -> torch.Tensor:
        if not self.cfg.use_cbc:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        feat = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        boundary = feat[:, 9]
        if torch.sum(boundary) <= 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        target = torch.tanh(feat[:, 8] + feat[:, 10] + feat[:, 12] + feat[:, -1])
        return F.mse_loss(torch.tanh(cbc_delta) * boundary, target.detach() * boundary)

    def _history_graph_tensor(self) -> torch.Tensor:
        return torch.as_tensor(np.stack(self.history_graphs), dtype=torch.float32, device=self.device).unsqueeze(0)

    def _history_action_tensor(self) -> torch.Tensor:
        return torch.as_tensor(np.stack(self.history_actions), dtype=torch.float32, device=self.device).unsqueeze(0)


def train_agent(env: COIMEnvironment, cfg: COIMConfig, verbose: bool = True) -> Tuple[PEPPOSEPCBCAgent, List[Dict[str, float]]]:
    set_seed(cfg.seed)
    agent = PEPPOSEPCBCAgent(env, cfg)
    history: List[Dict[str, float]] = []
    for episode in range(1, cfg.train_episodes + 1):
        env.reset()
        agent.init_history()
        trajectory: List[Transition] = []
        sep_rows: List[Dict[str, float]] = []
        total_reward = 0.0
        done = False
        last_info: Dict[str, float] = {}
        while not done:
            snapshot_index = env.t
            pred_opp, graph_emb, features_without_pred = agent.predict_opponent()
            action, log_prob, value, entropy, features, valid_mask = agent.select_action(pred_opp, train=True)
            opp_nodes = env.opponent_action(pred_opp)
            result = env.step(action, opp_nodes, pred_opp)
            opp_mask = np.zeros(env.num_nodes, dtype=np.float32)
            opp_mask[np.asarray(opp_nodes, dtype=np.int64)] = 1.0
            if cfg.use_sep:
                sep_rows.append(agent.update_sep(opp_mask, features_without_pred, snapshot_index))
            else:
                sep_rows.append({"sep_loss": 0.0, "sep_acc_at_k": 0.0, "sep_auc": 0.5, "sep_ndcg_at_k": 0.0})
            agent.append_history(graph_emb, opp_mask)
            trajectory.append(
                Transition(
                    features=features,
                    pred_opp=pred_opp,
                    snapshot_index=snapshot_index,
                    action_nodes=action,
                    old_log_prob=log_prob,
                    reward=result.reward,
                    done=result.done,
                    value=value,
                    entropy=entropy,
                    valid_mask=valid_mask,
                )
            )
            total_reward += result.reward
            done = result.done
            last_info = result.info
        policy_stats = agent.update_policy(trajectory)
        row = {
            "episode": episode,
            "reward": float(total_reward),
            "sep_loss": float(np.mean([item.get("sep_loss", 0.0) for item in sep_rows])),
            "sep_acc_at_k": float(np.mean([item.get("sep_acc_at_k", 0.0) for item in sep_rows])),
            "sep_auc": float(np.mean([item.get("sep_auc", 0.5) for item in sep_rows])),
            "sep_ndcg_at_k": float(np.mean([item.get("sep_ndcg_at_k", 0.0) for item in sep_rows])),
            **policy_stats,
            **{f"last_{key}": value for key, value in last_info.items() if isinstance(value, (int, float))},
        }
        history.append(row)
        if verbose:
            print(
                f"[episode {episode:03d}] reward={row['reward']:.4f} "
                f"sep_acc@k={row['sep_acc_at_k']:.4f} auc={row['sep_auc']:.4f} "
                f"actor={row['actor_loss']:.4f} critic={row['critic_loss']:.4f} "
                f"mix_kl={row['mix_kl']:.4f} meta={row['meta_loss']:.4f}"
            )
    return agent, history


def select_policy_seeds(agent: PEPPOSEPCBCAgent, env: COIMEnvironment, budget: int) -> List[int]:
    old_budget = agent.cfg.budget
    object.__setattr__(agent.cfg, "budget", int(budget))
    object.__setattr__(env.cfg, "budget", int(budget))
    try:
        env.reset()
        agent.env = env
        agent.init_history()
        pred_opp, _, _ = agent.predict_opponent()
        seeds, _, _, _, features, valid = agent.select_action(pred_opp, train=False)
        if agent.cfg.use_greedy_refinement:
            seeds = _refine_policy_seeds(agent, env, seeds, pred_opp, features, valid, int(budget))
        return seeds
    finally:
        object.__setattr__(agent.cfg, "budget", old_budget)
        object.__setattr__(env.cfg, "budget", old_budget)


def _refine_policy_seeds(
    agent: PEPPOSEPCBCAgent,
    env: COIMEnvironment,
    policy_seeds: Sequence[int],
    pred_opp: np.ndarray,
    features: np.ndarray,
    valid: np.ndarray,
    budget: int,
) -> List[int]:
    budget = min(int(budget), env.num_nodes)
    if budget <= 0:
        return []
    cache_key = (
        id(env.graph),
        budget,
        int(agent.cfg.greedy_refinement_candidate_limit),
        int(agent.cfg.greedy_refinement_swap_passes),
        bool(agent.cfg.use_signed_edges),
    )
    if cache_key in _REFINEMENT_CACHE:
        return list(_REFINEMENT_CACHE[cache_key])
    candidates = _refinement_candidates(agent, env, policy_seeds, pred_opp, features, valid, budget)
    selected = _forward_greedy(env, candidates, budget)
    if agent.cfg.greedy_refinement_swap_passes > 0:
        selected = _swap_improve(env, selected, candidates, int(agent.cfg.greedy_refinement_swap_passes))
    selected = sorted(selected[:budget])
    _REFINEMENT_CACHE[cache_key] = list(selected)
    return selected


def _refinement_candidates(
    agent: PEPPOSEPCBCAgent,
    env: COIMEnvironment,
    policy_seeds: Sequence[int],
    pred_opp: np.ndarray,
    features: np.ndarray,
    valid: np.ndarray,
    budget: int,
) -> List[int]:
    snapshot = env.snapshot(0)
    with torch.no_grad():
        probs, _, _, _ = agent._policy_distribution(features, env.t, "agent", valid)
    policy_scores = agent._candidate_scores(probs.detach().cpu().numpy(), features, pred_opp, valid)
    uncertainty = 1.0 - np.abs(env.graph.initial_opinions)
    celf_prior = snapshot.centrality + 0.3 * snapshot.bridge_score + 0.2 * uncertainty
    opponent_prior = snapshot.centrality * (1.0 + uncertainty) + 0.5 * snapshot.bridge_score
    fair_prior = snapshot.centrality + 0.4 * features[:, 12] + 0.2 * snapshot.bridge_score

    limit = max(int(agent.cfg.greedy_refinement_candidate_limit), budget)
    candidate_set = {int(node) for node in policy_seeds}
    for scores, take in (
        (policy_scores, limit),
        (celf_prior, max(limit, agent.cfg.baseline_greedy_candidate_limit)),
        (opponent_prior, max(budget * 2, limit // 2)),
        (fair_prior, max(budget * 2, limit // 2)),
    ):
        for node in _topk_indices(scores, min(int(take), env.num_nodes)):
            if valid[int(node)]:
                candidate_set.add(int(node))
    ordered = sorted(candidate_set, key=lambda node: (-float(policy_scores[node]), node))
    return ordered[: max(limit, budget)]


def _forward_greedy(env: COIMEnvironment, candidates: Sequence[int], budget: int) -> List[int]:
    selected: List[int] = []
    current_score = _evaluate_seed_score(env, selected)
    remaining = [int(node) for node in candidates]
    while len(selected) < budget and remaining:
        best_node = remaining[0]
        best_score = -np.inf
        for node in remaining:
            score = _evaluate_seed_score(env, selected + [node])
            if score > best_score:
                best_score = score
                best_node = node
        selected.append(best_node)
        current_score = best_score
        remaining = [node for node in remaining if node != best_node]
    return selected


def _swap_improve(env: COIMEnvironment, selected: Sequence[int], candidates: Sequence[int], passes: int) -> List[int]:
    selected_list = [int(node) for node in selected]
    candidate_list = [int(node) for node in candidates if int(node) not in set(selected_list)]
    best_score = _evaluate_seed_score(env, selected_list)
    for _ in range(max(0, int(passes))):
        improved = False
        for out_idx, out_node in enumerate(list(selected_list)):
            for in_node in candidate_list:
                trial = selected_list.copy()
                trial[out_idx] = in_node
                score = _evaluate_seed_score(env, trial)
                if score > best_score + 1.0e-8:
                    candidate_list.remove(in_node)
                    candidate_list.append(out_node)
                    selected_list = trial
                    best_score = score
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return selected_list


def _evaluate_seed_score(env: COIMEnvironment, seeds: Sequence[int]) -> float:
    summary, _ = env.simulate_fixed_seeds(seeds, record_time_curve=False)
    return float(summary["net_opinion_score"])


def _topk_indices(scores: np.ndarray, k: int) -> List[int]:
    scores = np.asarray(scores, dtype=np.float64)
    k = min(max(int(k), 0), scores.size)
    if k <= 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].astype(int).tolist()
