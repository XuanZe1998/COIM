from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coim.config import Config
from coim.data.graph_data import load_dynamic_graph
from coim.trainer.runner import rollout_seed_diffusion, train_agent


def parse_args() -> argparse.Namespace:
    # 独立实验脚本，便于直接批量导出预算曲线与时间曲线。
    parser = argparse.ArgumentParser(description="Run COIM experiments and export plots.")
    parser.add_argument("--dataset-path", type=str, default="datasets/soc-sign-bitcoinotc.csv")
    parser.add_argument("--max-nodes", type=int, default=512)
    parser.add_argument("--snapshots", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--communities", type=int, default=8)
    parser.add_argument("--budget-min", type=int, default=5)
    parser.add_argument("--budget-max", type=int, default=50)
    parser.add_argument("--budget-step", type=int, default=5)
    parser.add_argument("--time-budget", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments")
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> Config:
    # 实验阶段的 budget 默认用于时间曲线；预算曲线会在循环里覆盖它。
    return Config(
        dataset_path=args.dataset_path,
        max_nodes=args.max_nodes,
        num_snapshots=args.snapshots,
        history_len=min(4, args.snapshots),
        episode_len=args.snapshots,
        train_episodes=args.episodes,
        budget=args.time_budget,
        target_communities=args.communities,
        device=args.device,
    )


def budget_values(start: int, stop: int, step: int) -> List[int]:
    return list(range(start, stop + 1, step))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    # 将实验结果落盘，便于后续画图或写论文表格。
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_budget_curve(rows: List[dict], output_path: Path) -> None:
    # 横轴是种子数，纵轴是最终被激活节点的意见总得分。
    budgets = [row["budget"] for row in rows]
    scores = [row["total_opinion_score"] for row in rows]
    plt.figure(figsize=(8, 5))
    plt.plot(budgets, scores, marker="o", linewidth=2)
    plt.xlabel("Seed Nodes")
    plt.ylabel("Activated Opinion Score")
    plt.title("Seed Budget vs Activated Opinion Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_time_curve(rows: List[dict], output_path: Path) -> None:
    # 时间曲线观察固定种子规模下，扩散过程如何逐步放大意见得分。
    steps = [row["step"] for row in rows]
    scores = [row["total_opinion_score"] for row in rows]
    plt.figure(figsize=(8, 5))
    plt.plot(steps, scores, marker="o", linewidth=2)
    plt.xlabel("Time Step")
    plt.ylabel("Activated Opinion Score")
    plt.title("Time Step vs Activated Opinion Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_budget_curve(base_cfg: Config, output_dir: Path, budgets: Iterable[int]) -> List[dict]:
    # 对每个候选种子规模 k：重新训练/装配策略，选前 k 个种子，然后执行一次扩散评估。
    graph = load_dynamic_graph(base_cfg)
    rows: List[dict] = []
    for budget in budgets:
        cfg = replace(base_cfg, budget=budget)
        _, env, agent, _, _ = train_agent(cfg, graph=graph, verbose=False)
        summary, _, seed_nodes = rollout_seed_diffusion(agent, env, seed_count=budget, record_time_curve=False)
        rows.append(
            {
                "budget": budget,
                "selected_seed_count": len(seed_nodes),
                "activated_nodes": int(summary["activated_nodes"]),
                "positive_score": round(summary["positive_score"], 6),
                "negative_score": round(summary["negative_score"], 6),
                "total_opinion_score": round(summary["total_opinion_score"], 6),
                "mean_opinion": round(summary["mean_opinion"], 6),
            }
        )
        print(
            f"[budget={budget:02d}] score={summary['total_opinion_score']:.4f} "
            f"activated={int(summary['activated_nodes'])} "
            f"positive={summary['positive_score']:.4f} negative={summary['negative_score']:.4f}"
        )

    write_csv(
        output_dir / "budget_curve.csv",
        rows,
        ["budget", "selected_seed_count", "activated_nodes", "positive_score", "negative_score", "total_opinion_score", "mean_opinion"],
    )
    plot_budget_curve(rows, output_dir / "budget_curve.png")
    return rows


def run_time_curve(base_cfg: Config, output_dir: Path) -> List[dict]:
    # 固定一个种子数，记录每一步扩散后的激活节点得分。
    graph = load_dynamic_graph(base_cfg)
    _, env, agent, _, _ = train_agent(base_cfg, graph=graph, verbose=False)
    _, rows, _ = rollout_seed_diffusion(agent, env, seed_count=base_cfg.budget, record_time_curve=True)
    for row in rows:
        row["step"] = int(row["step"])
        row["activated_nodes"] = int(row["activated_nodes"])
        for key in ("positive_score", "negative_score", "total_opinion_score", "mean_opinion"):
            row[key] = round(row[key], 6)
    write_csv(
        output_dir / "time_curve.csv",
        rows,
        ["step", "activated_nodes", "positive_score", "negative_score", "total_opinion_score", "mean_opinion"],
    )
    plot_time_curve(rows, output_dir / "time_curve.png")
    return rows


if __name__ == "__main__":
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    base_cfg = make_config(args)
    budgets = budget_values(args.budget_min, args.budget_max, args.budget_step)

    print("running budget curve experiment...")
    run_budget_curve(base_cfg, output_dir, budgets)

    print("running time curve experiment...")
    time_cfg = replace(base_cfg, budget=args.time_budget)
    run_time_curve(time_cfg, output_dir)

    print(f"artifacts written to: {output_dir}")
