from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from coim.config import Config
from coim.data.graph_data import DynamicGraphData, load_dynamic_graph
from coim.env.coim_env import COIMEnv
from coim.trainer.agent import PECGDRLAgent, Transition
from coim.utils.seed import set_seed


def run_training(cfg: Config) -> None:
    # 训练入口：构建图、环境和 agent，完成训练后打印最终意见统计。
    _, env, _, _, _ = train_agent(cfg, verbose=True)
    final_positive = float(np.maximum(env.opinions, 0.0).sum())
    final_negative = float(np.maximum(-env.opinions, 0.0).sum())
    print("\nfinal opinion summary:")
    print(
        f"positive={final_positive:.4f} negative={final_negative:.4f} "
        f"net={final_positive - final_negative:.4f} "
        f"mean={env.opinions.mean():.4f} std={env.opinions.std():.4f}"
    )


def train_agent(
    cfg: Config,
    graph: DynamicGraphData | None = None,
    verbose: bool = True,
) -> Tuple[DynamicGraphData, COIMEnv, PECGDRLAgent, List[Dict[str, float]], Dict[str, float]]:
    # 完成一次完整训练，并返回训练后的环境、agent 和历史指标。
    set_seed(cfg.seed)
    graph = graph or load_dynamic_graph(cfg)
    env = COIMEnv(graph, cfg)
    agent = PECGDRLAgent(env, cfg)

    snapshot = graph.snapshots[-1]
    edge_count = int(sum(len(neighbors) for neighbors in snapshot.in_neighbors))
    boundary_nodes = int(snapshot.boundary_mask.sum())
    if verbose:
        print(
            f"dataset_nodes={graph.num_nodes} snapshots={len(graph.snapshots)} "
            f"directed_edges={edge_count} communities={len(snapshot.communities)} "
            f"boundary_nodes={boundary_nodes}"
        )

    history: List[Dict[str, float]] = []
    last_info: Dict[str, float] = {}
    for episode in range(1, cfg.train_episodes + 1):
        # 每个 episode 都在动态图上滚动一个完整时序。
        episode_stats, last_info = _run_training_episode(agent, env)
        history.append(episode_stats)
        if verbose:
            print(
                f"[episode {episode:03d}] reward={episode_stats['reward']:9.3f} "
                f"sep_loss={episode_stats['sep_loss']:.4f} sep_acc@k={episode_stats['sep_acc']:.4f} "
                f"actor={episode_stats['actor_loss']:.4f} critic={episode_stats['critic_loss']:.4f} "
                f"entropy={episode_stats['entropy']:.4f} mix_kl={episode_stats['mix_kl']:.4f} "
                f"comp={last_info.get('competitive_reward', 0.0):.3f} "
                f"block={last_info.get('block_reward', 0.0):.3f} "
                f"fair_dev={last_info.get('fairness_deviation', 0.0):.3f}"
            )

    return graph, env, agent, history, last_info


def rollout_policy(
    agent: PECGDRLAgent,
    env: COIMEnv,
    record_time_curve: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    # 这是原始的“每个时间步都重新选动作”的 rollout 方式，主要保留给训练后评估。
    raw_features = env.reset()
    agent.init_history()
    timeline: List[Dict[str, float]] = []
    initial_total = _total_opinion_score(env)

    if record_time_curve:
        timeline.append(_score_row(env, step=0, initial_total=initial_total))

    done = False
    while not done:
        snapshot_index = env.t
        pred_opp, graph_embedding = agent.predict_opponent(raw_features, snapshot_index)
        action_nodes, _, _, _ = agent.select_action(raw_features, pred_opp, snapshot_index)
        opp_nodes = agent.select_opponent_action(pred_opp)
        next_raw_features, _, done, _ = env.step(action_nodes, opp_nodes, pred_opp)

        opp_mask = np.zeros(env.num_nodes, dtype=np.float32)
        opp_mask[opp_nodes] = 1.0
        agent.append_history(graph_embedding, opp_mask)
        raw_features = next_raw_features

        if record_time_curve:
            timeline.append(_score_row(env, step=env.t, initial_total=initial_total))

    summary = _score_row(env, step=env.t, initial_total=initial_total)
    return summary, timeline


def rollout_seed_diffusion(
    agent: PECGDRLAgent,
    env: COIMEnv,
    seed_count: int,
    record_time_curve: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, float]], List[int]]:
    # 真实数据实验使用这个入口：
    # 先选一次种子节点，再调用环境中的自然扩散评估逻辑。
    env.reset()
    agent.init_history()
    raw_features = env.get_raw_features()
    pred_opp, _ = agent.predict_opponent(raw_features, snapshot_index=0)
    original_budget = agent.cfg.budget
    agent.cfg.budget = seed_count
    env.cfg.budget = seed_count
    try:
        seed_nodes, _, _, _ = agent.select_action(raw_features, pred_opp, snapshot_index=0)
    finally:
        # 选完种子后把 budget 恢复，避免影响其他流程。
        agent.cfg.budget = original_budget
        env.cfg.budget = original_budget
    summary, timeline = env.simulate_seed_diffusion(seed_nodes, record_time_curve=record_time_curve)
    summary["seed_count"] = float(len(seed_nodes))
    return summary, timeline, seed_nodes


def _run_training_episode(agent: PECGDRLAgent, env: COIMEnv) -> Tuple[Dict[str, float], Dict[str, float]]:
    # 采样一条完整轨迹：预测对手、选动作、环境推进、更新 SEP、最后做 PPO。
    raw_features = env.reset()
    agent.init_history()
    trajectory = []
    sep_metrics = []
    episode_reward = 0.0
    done = False
    last_info: Dict[str, float] = {}

    while not done:
        snapshot_index = env.t
        pred_opp, graph_embedding = agent.predict_opponent(raw_features, snapshot_index)
        action_nodes, old_log_prob, value, aux_features = agent.select_action(raw_features, pred_opp, snapshot_index)
        opp_nodes = agent.select_opponent_action(pred_opp)
        next_raw_features, reward, done, info = env.step(action_nodes, opp_nodes, pred_opp)

        opp_mask = np.zeros(env.num_nodes, dtype=np.float32)
        opp_mask[opp_nodes] = 1.0
        sep_metrics.append(agent.update_sep(raw_features, snapshot_index, opp_mask))
        agent.append_history(graph_embedding, opp_mask)

        trajectory.append(
            Transition(
                raw_features=raw_features,
                aux_features=aux_features,
                snapshot_index=snapshot_index,
                action_nodes=action_nodes,
                old_log_prob=old_log_prob,
                reward=reward,
                done=done,
                value=value,
            )
        )
        episode_reward += reward
        raw_features = next_raw_features
        last_info = info

    # 一条轨迹采完后，再集中执行 PPO 更新。
    policy_stats = agent.update_policy(trajectory)
    episode_stats = {
        "reward": episode_reward,
        "sep_loss": float(np.mean([item["sep_loss"] for item in sep_metrics])) if sep_metrics else 0.0,
        "sep_acc": float(np.mean([item["sep_acc"] for item in sep_metrics])) if sep_metrics else 0.0,
        **policy_stats,
    }
    return episode_stats, last_info


def _score_row(env: COIMEnv, step: int, initial_total: float) -> Dict[str, float]:
    # 旧口径：统计全网净意见及相对初始值的增益。
    positive = float(np.maximum(env.opinions, 0.0).sum())
    negative = float(np.maximum(-env.opinions, 0.0).sum())
    total = positive - negative
    return {
        "step": float(step),
        "positive_score": positive,
        "negative_score": negative,
        "total_opinion_score": total,
        "total_opinion_gain": total - initial_total,
        "mean_opinion": float(env.opinions.mean()),
    }


def _total_opinion_score(env: COIMEnv) -> float:
    positive = float(np.maximum(env.opinions, 0.0).sum())
    negative = float(np.maximum(-env.opinions, 0.0).sum())
    return positive - negative
