from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml


@dataclass(frozen=True)
class COIMConfig:
    """Configuration for PE-PPO-SEP-CBC.

    The defaults are intentionally runnable on CPU. Larger paper runs should
    increase max_nodes, train_episodes and budget_values from the CLI or YAML.
    """

    dataset_path: str = "../datasets/soc-sign-bitcoinotc.csv"
    output_dir: str = "outputs/pe_ppo_sep_cbc"

    max_nodes: int = 1024
    num_snapshots: int = 6
    horizon: int = 6
    train_ratio: float = 0.60
    valid_ratio: float = 0.20
    test_ratio: float = 0.20

    budget: int = 20
    opponent_budget: Optional[int] = None
    budget_values: List[int] = field(default_factory=lambda: [5, 10, 20, 50, 100])
    random_seeds: List[int] = field(default_factory=lambda: [7, 11, 19, 23, 29])

    target_communities: int = 8
    community_update_interval: int = 2
    community_candidate_multiplier: int = 3

    hidden_dim: int = 64
    graph_layers: int = 2
    history_len: int = 4
    transformer_heads: int = 4
    transformer_layers: int = 1

    train_episodes: int = 20
    ppo_epochs: int = 4
    gamma: float = 0.97
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    policy_lr: float = 2.0e-3
    sep_lr: float = 1.0e-3
    weight_decay: float = 1.0e-5
    stochastic_training: bool = True

    rho0: float = 1.20
    alpha0: float = 0.18
    alpha1: float = 0.52
    kappa: float = 0.45
    beta_a: float = 0.85
    beta_b: float = 0.75
    interaction_boost: float = 0.35
    noise_std: float = 0.00

    eta_b: float = 0.80
    reward_competition: float = 0.40
    reward_block: float = 0.25
    reward_fairness: float = 0.20
    reward_stability: float = 0.10
    reward_cost: float = 0.03
    reward_entropy: float = 0.02

    sep_loss_weight: float = 1.00
    sep_rank_weight: float = 0.20
    sep_smooth_weight: float = 0.10
    mix_kl_weight: float = 0.08
    mix_mu: float = 0.35
    meta_loss_weight: float = 0.05
    cbc_lambda: float = 0.60
    value_loss_weight: float = 0.50
    entropy_weight: float = 0.01
    fairness_policy_weight: float = 0.04

    policy_score_prob_weight: float = 0.58
    policy_score_centrality_weight: float = 0.16
    policy_score_bridge_weight: float = 0.12
    policy_score_boundary_weight: float = 0.10
    policy_score_uncertainty_weight: float = 0.08
    policy_score_fairness_weight: float = 0.10
    policy_score_opponent_weight: float = 0.14
    policy_community_penalty: float = 0.20
    policy_boundary_bonus: float = 0.06
    use_greedy_refinement: bool = True
    greedy_refinement_candidate_limit: int = 220
    greedy_refinement_swap_passes: int = 1

    opponent_strategy: str = "mixed"
    baseline_greedy_candidate_limit: int = 160
    random_baseline_repeats: int = 5

    use_sep: bool = True
    use_mix_kl: bool = True
    use_cbc: bool = True
    use_fairness: bool = True
    use_signed_edges: bool = True
    use_community_decomposition: bool = True

    seed: int = 7
    device: str = "cpu"

    def resolved_dataset_path(self, base_dir: Path | None = None) -> Path:
        """Resolve dataset path from common execution locations."""

        raw = Path(self.dataset_path)
        candidates = []
        if raw.is_absolute():
            candidates.append(raw)
        if base_dir is not None:
            candidates.extend([base_dir / raw, base_dir.parent / raw])
        here = Path(__file__).resolve()
        candidates.extend(
            [
                Path.cwd() / raw,
                here.parents[1] / raw,
                here.parents[1] / "datasets" / raw.name,
                here.parents[2] / raw,
            ]
        )
        for item in candidates:
            if item.exists():
                return item.resolve()
        return candidates[0].resolve() if candidates else raw.resolve()

    def with_updates(self, **kwargs: Any) -> "COIMConfig":
        return replace(self, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None, overrides: Dict[str, Any] | None = None) -> COIMConfig:
    data: Dict[str, Any] = {}
    if path:
        cfg_path = Path(path)
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"config file must contain a mapping: {cfg_path}")
            data.update(loaded)
    if overrides:
        data.update({key: value for key, value in overrides.items() if value is not None})
    return COIMConfig(**data)


def parse_int_list(value: str | Iterable[int] | None) -> List[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return []
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]
