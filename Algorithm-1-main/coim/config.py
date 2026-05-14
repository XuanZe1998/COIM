from dataclasses import dataclass


@dataclass
class Config:
    # 数据与图构建参数。
    dataset_path: str = "datasets/soc-sign-bitcoinotc.csv"
    max_nodes: int = 2048
    num_snapshots: int = 6
    history_len: int = 4
    episode_len: int = 6
    budget: int = 120
    target_communities: int = 8
    community_update_interval: int = 2

    # PPO 训练参数。
    gamma: float = 0.97
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    policy_lr: float = 2e-3
    sep_lr: float = 1e-3
    ppo_epochs: int = 3
    train_episodes: int = 10

    # 表征学习与对手建模网络规模。
    hidden_dim: int = 48
    transformer_heads: int = 4
    transformer_layers: int = 1

    # 观点传播动力学参数。
    trust_rho: float = 1.20
    interaction_boost: float = 0.40
    agent_push: float = 0.85
    opp_push: float = 0.75
    plasticity_base: float = 0.25
    plasticity_scale: float = 0.45
    exposure_decay: float = 0.80

    # 多目标奖励与辅助损失权重。
    block_weight: float = 0.45
    fairness_weight: float = 0.35
    stability_weight: float = 0.20
    cost_weight: float = 0.03
    entropy_weight: float = 0.01
    mix_kl_weight: float = 0.08
    fairness_bonus_scale: float = 0.60
    sep_smooth_weight: float = 0.15

    # 运行环境与随机种子。
    device: str = "cpu"
    seed: int = 7
