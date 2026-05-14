from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.agent import PEPPOSEPCBCAgent, select_policy_seeds, train_agent
from experiments.baselines import common_opponent_seeds, run_baselines
from experiments.config import COIMConfig, load_config, parse_int_list
from experiments.data import dataset_statistics, load_dataset_splits
from experiments.environment import COIMEnvironment
from experiments.metrics import paired_significance, summarize_repeated
from experiments.plotting import write_plot_package
from experiments.utils import ensure_dir, set_seed, timer, write_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PE-PPO-SEP-CBC experiments for dynamic COIM.")
    parser.add_argument("--mode", choices=["quick", "train", "baselines", "ablation", "full"], default="train")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--snapshots", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--budgets", type=str, default=None, help="comma-separated budgets, e.g. 5,10,20")
    parser.add_argument("--seeds", type=str, default=None, help="comma-separated random seeds")
    parser.add_argument("--communities", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--opponent", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "dataset_path": args.dataset_path,
        "output_dir": args.output_dir,
        "max_nodes": args.max_nodes,
        "num_snapshots": args.snapshots,
        "horizon": args.horizon,
        "train_episodes": args.episodes,
        "budget": args.budget,
        "target_communities": args.communities,
        "device": args.device,
        "opponent_strategy": args.opponent,
    }
    budgets = parse_int_list(args.budgets)
    seeds = parse_int_list(args.seeds)
    if budgets is not None:
        overrides["budget_values"] = budgets
    if seeds is not None:
        overrides["random_seeds"] = seeds
    cfg = load_config(args.config, overrides)
    if args.mode == "quick":
        cfg = cfg.with_updates(max_nodes=min(cfg.max_nodes, 256), train_episodes=min(cfg.train_episodes, 2), budget=min(cfg.budget, 10), budget_values=[5, 10])

    out_dir = _output_dir(cfg)
    ensure_dir(out_dir)
    write_json(out_dir / "config.json", cfg.to_dict())
    print(f"output_dir={out_dir}")
    print(f"dataset={cfg.resolved_dataset_path(ROOT)}")

    if args.mode in {"quick", "train", "full"}:
        run_training_protocol(cfg, out_dir, args.mode, verbose=not args.quiet)
    elif args.mode == "baselines":
        run_baseline_protocol(cfg, out_dir)
    elif args.mode == "ablation":
        run_ablation_protocol(cfg, out_dir, verbose=not args.quiet)


def run_training_protocol(cfg: COIMConfig, out_dir: Path, mode: str, verbose: bool) -> None:
    graphs = load_dataset_splits(cfg)
    stats_rows = dataset_statistics(graphs)
    write_csv(out_dir / "dataset_stats.csv", stats_rows)
    write_json(out_dir / "dataset_stats.json", {"rows": stats_rows})
    print_stats(stats_rows)

    if mode == "full":
        result_rows: List[Dict] = []
        training_rows: List[Dict] = []
        time_rows: List[Dict] = []
        for seed in cfg.random_seeds:
            for budget in _valid_budgets(cfg, graphs["test"].num_nodes):
                run_cfg = cfg.with_updates(seed=seed, budget=budget)
                rows, hist, timeline = _train_and_evaluate_once(run_cfg, graphs, out_dir, seed, budget, verbose)
                result_rows.extend(rows)
                training_rows.extend(hist)
                time_rows.extend(timeline)
        _write_main_results(out_dir, result_rows, training_rows)
        baseline_rows = []
        for seed in cfg.random_seeds:
            baseline_rows.extend(run_baselines(graphs["test"], cfg, _valid_budgets(cfg, graphs["test"].num_nodes), seed))
        write_csv(out_dir / "baseline_comparison.csv", baseline_rows)
        write_csv(out_dir / "significance.csv", paired_significance(result_rows + baseline_rows, "method", "net_opinion_score"))
        write_plot_package(out_dir, result_rows, baseline_rows, training_rows, time_rows)
        return

    seed = cfg.seed
    rows, hist, time_rows = _train_and_evaluate_once(cfg, graphs, out_dir, seed, cfg.budget, verbose)
    _write_main_results(out_dir, rows, hist)
    baseline_rows = run_baselines(graphs["test"], cfg, _valid_budgets(cfg, graphs["test"].num_nodes), seed)
    write_csv(out_dir / "baseline_comparison.csv", baseline_rows)
    write_plot_package(out_dir, rows, baseline_rows, hist, time_rows)


def run_baseline_protocol(cfg: COIMConfig, out_dir: Path) -> None:
    graphs = load_dataset_splits(cfg)
    write_csv(out_dir / "dataset_stats.csv", dataset_statistics(graphs))
    rows: List[Dict] = []
    for seed in cfg.random_seeds:
        rows.extend(run_baselines(graphs["test"], cfg, _valid_budgets(cfg, graphs["test"].num_nodes), seed))
    write_csv(out_dir / "baseline_comparison.csv", rows)
    summary = summarize_repeated(rows, ["method", "budget"], ["net_opinion_score", "positive_score", "negative_score", "fairness_deviation"])
    write_csv(out_dir / "baseline_summary.csv", summary)
    write_plot_package(out_dir, baseline_rows=rows)


def run_ablation_protocol(cfg: COIMConfig, out_dir: Path, verbose: bool) -> None:
    variants = {
        "PE-PPO-SEP-CBC": {},
        "w/o SEP": {"use_sep": False},
        "w/o mix-KL": {"use_mix_kl": False},
        "w/o CBC": {"use_cbc": False},
        "w/o fairness": {"use_fairness": False},
        "w/o signed edge": {"use_signed_edges": False},
        "global-only PPO": {"use_community_decomposition": False, "use_cbc": False},
        "community-only PPO": {"use_cbc": False, "use_sep": False},
    }
    rows: List[Dict] = []
    training_rows: List[Dict] = []
    time_rows: List[Dict] = []
    for name, updates in variants.items():
        run_cfg = cfg.with_updates(**updates)
        graphs = load_dataset_splits(run_cfg)
        for seed in cfg.random_seeds:
            trial_cfg = run_cfg.with_updates(seed=seed)
            trial_rows, trial_hist, trial_time = _train_and_evaluate_once(
                trial_cfg, graphs, out_dir / "ablation" / name.replace("/", "_"), seed, trial_cfg.budget, verbose
            )
            for hist_row in trial_hist:
                hist_row["method"] = name
                training_rows.append(hist_row)
            for time_row in trial_time:
                time_row["method"] = name
                time_rows.append(time_row)
            for row in trial_rows:
                if row["budget"] == trial_cfg.budget:
                    row["method"] = name
                    rows.append(row)
    write_csv(out_dir / "ablation.csv", rows)
    write_csv(out_dir / "ablation_summary.csv", summarize_repeated(rows, ["method", "budget"], ["net_opinion_score", "fairness_deviation", "sep_acc_at_k"]))
    write_plot_package(out_dir, training_rows=training_rows, time_rows=time_rows, ablation_rows=rows)


def _train_and_evaluate_once(
    cfg: COIMConfig,
    graphs: Dict[str, object],
    out_dir: Path,
    seed: int,
    budget: int,
    verbose: bool,
) -> tuple[List[Dict], List[Dict], List[Dict]]:
    set_seed(seed)
    run_dir = ensure_dir(out_dir / f"seed_{seed}_budget_{budget}")
    train_env = COIMEnvironment(graphs["train"], cfg, train=True)
    with timer() as train_time:
        agent, history = train_agent(train_env, cfg, verbose=verbose)
    for row in history:
        row["seed"] = seed
        row["budget"] = budget
        row["train_seconds"] = train_time["seconds"]
    write_csv(run_dir / "training_history.csv", history)
    agent.save(str(run_dir / "pe_ppo_sep_cbc.pt"))

    eval_rows = _evaluate_agent(agent, graphs["test"], cfg, seed)
    write_csv(run_dir / "budget_curve.csv", eval_rows)
    _plot_budget_curve(eval_rows, run_dir / "budget_curve.png")

    time_rows = _time_curve(agent, graphs["test"], cfg, seed, budget)
    write_csv(run_dir / "time_curve.csv", time_rows)
    _plot_time_curve(time_rows, run_dir / "time_curve.png")
    write_plot_package(run_dir, eval_rows, training_rows=history, time_rows=time_rows)
    return eval_rows, history, time_rows


def _evaluate_agent(agent: PEPPOSEPCBCAgent, graph, cfg: COIMConfig, seed: int) -> List[Dict]:
    rows: List[Dict] = []
    for budget in _valid_budgets(cfg, graph.num_nodes):
        eval_cfg = cfg.with_updates(seed=seed, budget=int(budget))
        env = COIMEnvironment(graph, eval_cfg, train=False)
        seeds = select_policy_seeds(agent, env, int(budget))
        summary, _ = env.simulate_fixed_seeds(seeds, record_time_curve=False)
        opponent_nodes = common_opponent_seeds(graph, eval_cfg)
        competitive_summary, _ = env.simulate_fixed_seeds(seeds, opponent_nodes=opponent_nodes, record_time_curve=False)
        rows.append(
            {
                "method": "PE-PPO-SEP-CBC",
                "seed": seed,
                "budget": int(budget),
                "selected_seed_count": len(seeds),
                "seed_nodes": " ".join(str(item) for item in seeds),
                "opponent_seed_nodes": " ".join(str(item) for item in opponent_nodes),
                **summary,
                **{f"competitive_{key}": value for key, value in competitive_summary.items()},
            }
        )
    return rows


def _time_curve(agent: PEPPOSEPCBCAgent, graph, cfg: COIMConfig, seed: int, budget: int) -> List[Dict]:
    eval_cfg = cfg.with_updates(seed=seed, budget=int(budget))
    env = COIMEnvironment(graph, eval_cfg, train=False)
    seeds = select_policy_seeds(agent, env, int(budget))
    _, timeline = env.simulate_fixed_seeds(seeds, record_time_curve=True)
    for row in timeline:
        row["method"] = "PE-PPO-SEP-CBC"
        row["seed"] = seed
        row["budget"] = int(budget)
    return timeline


def _write_main_results(out_dir: Path, rows: List[Dict], history: List[Dict]) -> None:
    write_csv(out_dir / "pe_ppo_sep_cbc_results.csv", rows)
    write_csv(out_dir / "training_history_all.csv", history)
    summary = summarize_repeated(rows, ["method", "budget"], ["net_opinion_score", "positive_score", "negative_score", "fairness_deviation", "active_nodes"])
    write_csv(out_dir / "pe_ppo_sep_cbc_summary.csv", summary)
    _plot_budget_curve(rows, out_dir / "budget_curve.png")


def _valid_budgets(cfg: COIMConfig, num_nodes: int) -> List[int]:
    out = []
    for budget in cfg.budget_values:
        if budget <= num_nodes:
            out.append(int(budget))
    if cfg.budget not in out and cfg.budget <= num_nodes:
        out.append(int(cfg.budget))
    return sorted(set(out))


def _plot_budget_curve(rows: Sequence[Dict], path: Path) -> None:
    if not rows:
        return
    grouped: Dict[str, List[Dict]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("method", "method")), []).append(row)
    plt.figure(figsize=(8, 5))
    for method, items in grouped.items():
        items = sorted(items, key=lambda row: int(row["budget"]))
        budgets = [int(row["budget"]) for row in items]
        scores = [float(row["net_opinion_score"]) for row in items]
        plt.plot(budgets, scores, marker="o", linewidth=2, label=method)
    plt.xlabel("Seed budget")
    plt.ylabel("Net opinion score")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def _plot_time_curve(rows: Sequence[Dict], path: Path) -> None:
    if not rows:
        return
    rows = sorted(rows, key=lambda row: int(row["step"]))
    plt.figure(figsize=(8, 5))
    plt.plot([int(row["step"]) for row in rows], [float(row["net_opinion_score"]) for row in rows], marker="o", linewidth=2)
    plt.xlabel("Propagation step")
    plt.ylabel("Net opinion score")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def _output_dir(cfg: COIMConfig) -> Path:
    path = Path(cfg.output_dir)
    if not path.is_absolute():
        if path.parts and path.parts[0] == ROOT.name:
            path = ROOT.parent / path
        else:
            path = ROOT / path
    return path.resolve()


def print_stats(rows: Sequence[Dict]) -> None:
    for row in rows:
        print(
            f"[{row['split']}] nodes={row['nodes']} raw_edges={row['raw_edges']} "
            f"snapshot_edges={row['snapshot_edges']} communities={row['communities']} "
            f"boundary_ratio={row['boundary_ratio']}"
        )


if __name__ == "__main__":
    main()
