from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot summary figures for Algorithm-2 full-run CSV outputs.")
    parser.add_argument("--results", required=True, type=Path, help="Path to pe_ppo_sep_cbc_results.csv")
    parser.add_argument("--baseline", required=True, type=Path, help="Path to baseline_comparison.csv")
    parser.add_argument("--significance", required=True, type=Path, help="Path to significance.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for generated figures")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str) -> float:
    if value == "" or value is None:
        return math.nan
    return float(value)


def aggregate_metric(rows: list[dict[str, str]], metric: str) -> dict[str, dict[int, tuple[float, float, int]]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        method = row["method"]
        budget = int(float(row["budget"]))
        grouped[method][budget].append(to_float(row[metric]))

    out: dict[str, dict[int, tuple[float, float, int]]] = {}
    for method, budget_map in grouped.items():
        out[method] = {}
        for budget, values in budget_map.items():
            mu = mean(values)
            sigma = stdev(values) if len(values) > 1 else 0.0
            out[method][budget] = (mu, sigma, len(values))
    return out


def plot_budget_metric(
    aggregated: dict[str, dict[int, tuple[float, float, int]]],
    metric_label: str,
    output_path: Path,
    title: str,
    highlight_method: str = "PE-PPO-SEP-CBC",
) -> None:
    methods = sorted(
        aggregated.keys(),
        key=lambda item: (item != highlight_method, item.lower()),
    )
    plt.figure(figsize=(12, 7))
    cmap = plt.get_cmap("tab10")

    for idx, method in enumerate(methods):
        budget_map = aggregated[method]
        budgets = sorted(budget_map.keys())
        means = [budget_map[budget][0] for budget in budgets]
        stds = [budget_map[budget][1] for budget in budgets]
        color = cmap(idx % 10)
        linewidth = 3 if method == highlight_method else 1.8
        alpha = 1.0 if method == highlight_method else 0.9
        zorder = 4 if method == highlight_method else 2
        plt.plot(budgets, means, marker="o", linewidth=linewidth, color=color, alpha=alpha, label=method, zorder=zorder)
        plt.fill_between(budgets, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=color, alpha=0.12)

    plt.title(title)
    plt.xlabel("Budget")
    plt.ylabel(metric_label)
    plt.xticks(sorted({budget for budget_map in aggregated.values() for budget in budget_map.keys()}))
    plt.grid(alpha=0.25)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_significance(rows: list[dict[str, str]], output_path: Path) -> None:
    methods = [row["method"] for row in rows]
    mean_diffs = [to_float(row["mean_diff"]) for row in rows]
    p_values = [to_float(row["wilcoxon_p"]) for row in rows]
    colors = ["#d62728" if p < 0.05 else "#4e79a7" for p in p_values]

    plt.figure(figsize=(10, 5.5))
    bars = plt.barh(methods, mean_diffs, color=colors, alpha=0.9)
    plt.axvline(0.0, color="black", linewidth=1)
    plt.title("PE-PPO-SEP-CBC vs Baselines: Mean Difference in Net Opinion Score")
    plt.xlabel("Mean Difference (PE-PPO-SEP-CBC - Baseline)")
    plt.ylabel("Baseline")
    plt.grid(axis="x", alpha=0.25)

    for bar, mean_diff, p_value in zip(bars, mean_diffs, p_values):
        x = bar.get_width()
        x_text = x + 0.3 if x >= 0 else x - 0.3
        ha = "left" if x >= 0 else "right"
        plt.text(x_text, bar.get_y() + bar.get_height() / 2, f"p={p_value:.4g}", va="center", ha=ha, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_pvalue_bars(rows: list[dict[str, str]], output_path: Path) -> None:
    methods = [row["method"] for row in rows]
    p_values = [to_float(row["wilcoxon_p"]) for row in rows]
    neg_log_p = [-math.log10(max(p, 1e-12)) for p in p_values]
    colors = ["#59a14f" if p < 0.05 else "#bab0ab" for p in p_values]

    plt.figure(figsize=(10, 5.5))
    bars = plt.bar(methods, neg_log_p, color=colors, alpha=0.9)
    threshold = -math.log10(0.05)
    plt.axhline(threshold, color="#e15759", linestyle="--", linewidth=1.5, label="p=0.05")
    plt.title("Wilcoxon Significance by Baseline")
    plt.ylabel("-log10(p-value)")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)

    for bar, p_value in zip(bars, p_values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03, f"{p_value:.3g}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = read_csv(args.results)
    baseline_rows = read_csv(args.baseline)
    significance_rows = read_csv(args.significance)
    combined_rows = result_rows + baseline_rows

    plot_budget_metric(
        aggregate_metric(combined_rows, "net_opinion_score"),
        metric_label="Net Opinion Score",
        output_path=args.output_dir / "budget_net_opinion_comparison.png",
        title="Budget vs Net Opinion Score",
    )
    plot_budget_metric(
        aggregate_metric(combined_rows, "competitive_net_opinion_score"),
        metric_label="Competitive Net Opinion Score",
        output_path=args.output_dir / "budget_competitive_net_opinion_comparison.png",
        title="Budget vs Competitive Net Opinion Score",
    )
    plot_budget_metric(
        aggregate_metric(combined_rows, "fairness_deviation"),
        metric_label="Fairness Deviation",
        output_path=args.output_dir / "budget_fairness_comparison.png",
        title="Budget vs Fairness Deviation",
    )
    plot_significance(significance_rows, args.output_dir / "significance_mean_difference.png")
    plot_pvalue_bars(significance_rows, args.output_dir / "significance_wilcoxon_pvalues.png")


if __name__ == "__main__":
    main()
