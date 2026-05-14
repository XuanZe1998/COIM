from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from coim.config import Config
from coim.trainer.runner import run_training
from experiments.run_experiments import (
    budget_values,
    ensure_dir,
    run_budget_curve,
    run_time_curve,
)


def parse_args() -> argparse.Namespace:
    # 统一入口：训练和实验都从 main.py 进入。
    parser = argparse.ArgumentParser(description="COIM project entrypoint")
    parser.add_argument(
        "--mode",
        choices=("train", "experiments"),
        default="train",
        help="train: run policy training; experiments: run seed diffusion experiments",
    )
    parser.add_argument("--dataset-path", type=str, default="datasets/soc-sign-bitcoinotc.csv")
    parser.add_argument("--max-nodes", type=int, default=512)
    parser.add_argument("--snapshots", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--communities", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument("--budget", type=int, default=50, help="training budget or time-curve seed count")
    parser.add_argument("--budget-min", type=int, default=5)
    parser.add_argument("--budget-max", type=int, default=50)
    parser.add_argument("--budget-step", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="outputs/experiments")
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> Config:
    # 将命令行参数收敛为统一配置对象，供训练和实验共用。
    return Config(
        dataset_path=args.dataset_path,
        max_nodes=args.max_nodes,
        num_snapshots=args.snapshots,
        history_len=min(4, args.snapshots),
        episode_len=args.snapshots,
        train_episodes=args.episodes,
        budget=args.budget,
        target_communities=args.communities,
        device=args.device,
    )


def run_experiments_from_main(args: argparse.Namespace) -> None:
    # 实验模式下输出两类结果：种子规模曲线和扩散时间曲线。
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    base_cfg = make_config(args)
    budgets = budget_values(args.budget_min, args.budget_max, args.budget_step)

    print("running budget curve experiment...")
    run_budget_curve(base_cfg, output_dir, budgets)

    print("running time curve experiment...")
    run_time_curve(replace(base_cfg, budget=args.budget), output_dir)

    print(f"artifacts written to: {output_dir}")


def main() -> None:
    args = parse_args()
    cfg = make_config(args)
    if args.mode == "train":
        # 训练模式：运行策略学习。
        run_training(cfg)
        return
    # 实验模式：固定种子数后执行扩散并导出图表。
    run_experiments_from_main(args)


if __name__ == "__main__":
    main()
