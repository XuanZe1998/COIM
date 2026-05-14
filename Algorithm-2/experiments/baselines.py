from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

from .config import COIMConfig
from .data import DynamicGraphData
from .environment import COIMEnvironment


def evaluate_seed_set(graph: DynamicGraphData, cfg: COIMConfig, seeds: Sequence[int], record_time_curve: bool = False):
    env = COIMEnvironment(graph, cfg.with_updates(train_episodes=cfg.train_episodes), train=False)
    return env.simulate_fixed_seeds(seeds, record_time_curve=record_time_curve)


def evaluate_seed_set_with_common_opponent(
    graph: DynamicGraphData,
    cfg: COIMConfig,
    seeds: Sequence[int],
    record_time_curve: bool = False,
):
    env = COIMEnvironment(graph, cfg.with_updates(train_episodes=cfg.train_episodes), train=False)
    opponent_nodes = common_opponent_seeds(graph, cfg)
    return env.simulate_fixed_seeds(seeds, opponent_nodes=opponent_nodes, record_time_curve=record_time_curve)


def common_opponent_seeds(graph: DynamicGraphData, cfg: COIMConfig) -> List[int]:
    env = COIMEnvironment(graph, cfg, train=False)
    # Common opponent for all methods in budget evaluation. It uses the same
    # environment opponent rule without giving any method test-label access.
    pred = np.zeros(graph.num_nodes, dtype=np.float32)
    return env.opponent_action(pred, strategy=cfg.opponent_strategy)


def select_baseline_seeds(method: str, graph: DynamicGraphData, cfg: COIMConfig, budget: int, seed: int) -> List[int]:
    rng = np.random.default_rng(seed)
    snapshot = graph.snapshots[0]
    budget = min(int(budget), graph.num_nodes)
    if budget <= 0:
        return []
    if method == "Random":
        return sorted(rng.choice(graph.num_nodes, size=budget, replace=False).astype(int).tolist())
    if method == "Degree":
        return _topk(snapshot.degree, budget)
    if method == "PageRank":
        return _topk(snapshot.centrality, budget)
    if method == "Community-Greedy":
        return _community_degree(snapshot.communities, snapshot.centrality + 0.2 * snapshot.bridge_score, budget)
    if method == "Fair-Degree":
        size_penalty = np.zeros(graph.num_nodes, dtype=np.float32)
        for group in snapshot.communities:
            size_penalty[group] = 1.0 / max(len(group), 1)
        return _topk(snapshot.centrality + 0.4 * size_penalty + 0.2 * snapshot.bridge_score, budget)
    if method == "Opponent-Aware":
        uncertainty = 1.0 - np.abs(graph.initial_opinions)
        scores = snapshot.centrality * (1.0 + uncertainty) + 0.5 * snapshot.bridge_score
        return _topk(scores, budget)
    if method == "CELF-Greedy":
        return _celf_greedy(graph, cfg, budget)
    raise ValueError(f"unknown baseline method: {method}")


def run_baselines(
    graph: DynamicGraphData,
    cfg: COIMConfig,
    budgets: Iterable[int],
    seed: int,
    methods: Sequence[str] | None = None,
) -> List[Dict[str, float | int | str]]:
    methods = methods or ["Random", "Degree", "PageRank", "Community-Greedy", "Fair-Degree", "Opponent-Aware", "CELF-Greedy"]
    rows: List[Dict[str, float | int | str]] = []
    for budget in budgets:
        eval_cfg = cfg.with_updates(budget=int(budget), seed=seed)
        for method in methods:
            repeats = cfg.random_baseline_repeats if method == "Random" else 1
            for rep in range(repeats):
                seeds = select_baseline_seeds(method, graph, eval_cfg, int(budget), seed + rep)
                summary, _ = evaluate_seed_set(graph, eval_cfg, seeds, record_time_curve=False)
                competitive_summary, _ = evaluate_seed_set_with_common_opponent(
                    graph, eval_cfg, seeds, record_time_curve=False
                )
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "repeat": rep,
                        "budget": int(budget),
                        "selected_seed_count": len(seeds),
                        **summary,
                        **{f"competitive_{key}": value for key, value in competitive_summary.items()},
                    }
                )
    return rows


def _topk(scores: np.ndarray, budget: int) -> List[int]:
    budget = min(int(budget), len(scores))
    idx = np.argpartition(-scores, budget - 1)[:budget]
    return sorted(idx[np.argsort(-scores[idx])].astype(int).tolist())


def _community_degree(communities: Sequence[np.ndarray], scores: np.ndarray, budget: int) -> List[int]:
    sizes = np.array([len(group) for group in communities], dtype=np.float64)
    if sizes.sum() <= 0:
        return _topk(scores, budget)
    raw = sizes / sizes.sum() * budget
    alloc = np.floor(raw).astype(int)
    while alloc.sum() < budget:
        alloc[int(np.argmax(raw - alloc))] += 1
    selected: List[int] = []
    for cid, group in enumerate(communities):
        local_budget = min(int(alloc[cid]), len(group))
        if local_budget <= 0:
            continue
        local_scores = scores[group]
        local_idx = np.argpartition(-local_scores, local_budget - 1)[:local_budget]
        selected.extend(group[local_idx].astype(int).tolist())
    if len(selected) < budget:
        remaining = np.array([node for node in range(len(scores)) if node not in set(selected)], dtype=np.int64)
        if remaining.size:
            extra = min(budget - len(selected), remaining.size)
            local_scores = scores[remaining]
            local_idx = np.argpartition(-local_scores, extra - 1)[:extra]
            selected.extend(remaining[local_idx].astype(int).tolist())
    return sorted(selected[:budget])


def _celf_greedy(graph: DynamicGraphData, cfg: COIMConfig, budget: int) -> List[int]:
    snapshot = graph.snapshots[0]
    candidate_limit = min(cfg.baseline_greedy_candidate_limit, graph.num_nodes)
    candidate_scores = snapshot.centrality + 0.3 * snapshot.bridge_score + 0.2 * (1.0 - np.abs(graph.initial_opinions))
    candidates = _topk(candidate_scores, candidate_limit)
    selected: List[int] = []
    current_score = _evaluate_net(graph, cfg, selected)
    heap: List[Dict[str, float | int]] = []
    for node in candidates:
        score = _evaluate_net(graph, cfg, [node])
        heap.append({"node": node, "gain": score - current_score, "updated": 0})
    heap.sort(key=lambda item: -float(item["gain"]))

    while len(selected) < budget and heap:
        best = heap.pop(0)
        if int(best["updated"]) == len(selected):
            selected.append(int(best["node"]))
            current_score += float(best["gain"])
            heap = [item for item in heap if int(item["node"]) not in selected]
            continue
        node = int(best["node"])
        score = _evaluate_net(graph, cfg, selected + [node])
        best["gain"] = score - current_score
        best["updated"] = len(selected)
        heap.append(best)
        heap.sort(key=lambda item: -float(item["gain"]))

    if len(selected) < budget:
        for node in candidates:
            if node not in selected:
                selected.append(node)
                if len(selected) >= budget:
                    break
    return sorted(selected[:budget])


def _evaluate_net(graph: DynamicGraphData, cfg: COIMConfig, seeds: Sequence[int]) -> float:
    env = COIMEnvironment(graph, cfg, train=False)
    summary, _ = env.simulate_fixed_seeds(seeds, record_time_curve=False)
    return float(summary["net_opinion_score"])
