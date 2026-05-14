from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .metrics import summarize_repeated
from .utils import ensure_dir, write_csv, write_json


BUDGET_METRICS = [
    "net_opinion_score",
    "positive_score",
    "negative_score",
    "active_nodes",
    "mean_opinion",
    "fairness_deviation",
    "community_coverage",
    "boundary_seed_ratio",
    "avg_stability",
    "competitive_net_opinion_score",
    "competitive_positive_score",
    "competitive_negative_score",
    "competitive_active_nodes",
    "competitive_fairness_deviation",
    "competitive_community_coverage",
    "competitive_boundary_seed_ratio",
    "competitive_avg_stability",
]

TIME_METRICS = [
    "net_opinion_score",
    "positive_score",
    "negative_score",
    "active_nodes",
    "mean_opinion",
    "fairness_deviation",
    "stability",
]

TRAINING_METRICS = [
    "reward",
    "sep_loss",
    "sep_acc_at_k",
    "sep_auc",
    "sep_ndcg_at_k",
    "actor_loss",
    "critic_loss",
    "entropy",
    "mix_kl",
    "meta_loss",
]

ABLATION_METRICS = [
    "net_opinion_score",
    "positive_score",
    "negative_score",
    "fairness_deviation",
    "community_coverage",
    "boundary_seed_ratio",
    "avg_stability",
]


def write_plot_package(
    out_dir: Path,
    method_rows: Sequence[Dict] | None = None,
    baseline_rows: Sequence[Dict] | None = None,
    training_rows: Sequence[Dict] | None = None,
    time_rows: Sequence[Dict] | None = None,
    ablation_rows: Sequence[Dict] | None = None,
) -> None:
    plot_dir = ensure_dir(out_dir / "plot_data")
    figure_dir = ensure_dir(out_dir / "figures")
    method_rows = list(method_rows or [])
    baseline_rows = list(baseline_rows or [])
    training_rows = list(training_rows or [])
    time_rows = list(time_rows or [])
    ablation_rows = list(ablation_rows or [])

    all_budget_rows = method_rows + baseline_rows
    budget_xy = _budget_xy_rows(all_budget_rows)
    budget_summary_xy = _budget_summary_xy_rows(all_budget_rows)
    training_xy = _training_xy_rows(training_rows)
    time_xy = _time_xy_rows(time_rows)
    ablation_xy = _ablation_xy_rows(ablation_rows)
    ablation_summary_xy = _ablation_summary_xy_rows(ablation_rows)

    write_csv(plot_dir / "budget_curves_xy.csv", budget_xy)
    write_csv(plot_dir / "budget_curves_summary_xy.csv", budget_summary_xy)
    write_csv(plot_dir / "training_curves_xy.csv", training_xy)
    write_csv(plot_dir / "time_curves_xy.csv", time_xy)
    write_csv(plot_dir / "ablation_xy.csv", ablation_xy)
    write_csv(plot_dir / "ablation_summary_xy.csv", ablation_summary_xy)
    write_csv(plot_dir / "all_xy.csv", budget_xy + training_xy + time_xy + ablation_xy)
    write_json(
        plot_dir / "metric_catalog.json",
        {
            "budget_x": "budget",
            "time_x": "step",
            "training_x": "episode",
            "ablation_x": "method_index with method name in x_label",
            "budget_metrics": BUDGET_METRICS,
            "time_metrics": TIME_METRICS,
            "training_metrics": TRAINING_METRICS,
            "ablation_metrics": ABLATION_METRICS,
        },
    )

    _plot_budget_metric_grid(budget_summary_xy, figure_dir)
    _plot_time_metric_grid(time_xy, figure_dir)
    _plot_training_metric_grid(training_xy, figure_dir)
    _plot_ablation_bars(ablation_xy, figure_dir)


def _budget_xy_rows(rows: Sequence[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for row in rows:
        for metric in BUDGET_METRICS:
            if metric not in row:
                continue
            out.append(
                _xy_row(
                    figure="budget_curve",
                    metric=metric,
                    series=str(row.get("method", "method")),
                    x_name="budget",
                    x=float(row["budget"]),
                    x_label=str(row["budget"]),
                    y=float(row[metric]),
                    seed=row.get("seed", ""),
                    budget=row.get("budget", ""),
                )
            )
    return out


def _budget_summary_xy_rows(rows: Sequence[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for metric in BUDGET_METRICS:
        metric_rows = [row for row in rows if metric in row]
        summary = summarize_repeated(metric_rows, ["method", "budget"], [metric])
        for row in summary:
            out.append(
                _xy_row(
                    figure="budget_curve_summary",
                    metric=metric,
                    series=str(row["method"]),
                    x_name="budget",
                    x=float(row["budget"]),
                    x_label=str(row["budget"]),
                    y=float(row[f"{metric}_mean"]),
                    y_std=float(row.get(f"{metric}_std", 0.0)),
                    runs=row.get("runs", 1),
                    budget=row.get("budget", ""),
                )
            )
    return out


def _training_xy_rows(rows: Sequence[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for row in rows:
        method = row.get("method")
        series = f"seed={row.get('seed', '')},budget={row.get('budget', '')}"
        if method:
            series = f"{method},{series}"
        for metric in TRAINING_METRICS:
            if metric not in row:
                continue
            out.append(
                _xy_row(
                    figure="training_curve",
                    metric=metric,
                    series=series,
                    x_name="episode",
                    x=float(row["episode"]),
                    x_label=str(row["episode"]),
                    y=float(row[metric]),
                    seed=row.get("seed", ""),
                    budget=row.get("budget", ""),
                )
            )
    return out


def _time_xy_rows(rows: Sequence[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for row in rows:
        series = str(row.get("method", "method"))
        if "seed" in row:
            series = f"{series},seed={row.get('seed')},budget={row.get('budget')}"
        for metric in TIME_METRICS:
            if metric not in row:
                continue
            out.append(
                _xy_row(
                    figure="time_curve",
                    metric=metric,
                    series=series,
                    x_name="step",
                    x=float(row["step"]),
                    x_label=str(row["step"]),
                    y=float(row[metric]),
                    seed=row.get("seed", ""),
                    budget=row.get("budget", ""),
                )
            )
    return out


def _ablation_xy_rows(rows: Sequence[Dict]) -> List[Dict]:
    methods = list(dict.fromkeys(str(row.get("method", "")) for row in rows))
    method_index = {method: idx for idx, method in enumerate(methods)}
    out: List[Dict] = []
    for row in rows:
        method = str(row.get("method", ""))
        for metric in ABLATION_METRICS:
            if metric not in row:
                continue
            out.append(
                _xy_row(
                    figure="ablation_bar",
                    metric=metric,
                    series=method,
                    x_name="method_index",
                    x=float(method_index[method]),
                    x_label=method,
                    y=float(row[metric]),
                    seed=row.get("seed", ""),
                    budget=row.get("budget", ""),
                )
            )
    return out


def _ablation_summary_xy_rows(rows: Sequence[Dict]) -> List[Dict]:
    methods = list(dict.fromkeys(str(row.get("method", "")) for row in rows))
    method_index = {method: idx for idx, method in enumerate(methods)}
    out: List[Dict] = []
    for metric in ABLATION_METRICS:
        metric_rows = [row for row in rows if metric in row]
        summary = summarize_repeated(metric_rows, ["method", "budget"], [metric])
        for row in summary:
            method = str(row["method"])
            out.append(
                _xy_row(
                    figure="ablation_bar_summary",
                    metric=metric,
                    series=method,
                    x_name="method_index",
                    x=float(method_index[method]),
                    x_label=method,
                    y=float(row[f"{metric}_mean"]),
                    y_std=float(row.get(f"{metric}_std", 0.0)),
                    budget=row.get("budget", ""),
                    runs=row.get("runs", 1),
                )
            )
    return out


def _xy_row(
    figure: str,
    metric: str,
    series: str,
    x_name: str,
    x: float,
    x_label: str,
    y: float,
    y_std: float = 0.0,
    seed: int | str = "",
    budget: int | str = "",
    runs: int | str = "",
) -> Dict:
    return {
        "figure": figure,
        "metric": metric,
        "series": series,
        "x_name": x_name,
        "x": x,
        "x_label": x_label,
        "y_name": metric,
        "y": y,
        "y_std": y_std,
        "seed": seed,
        "budget": budget,
        "runs": runs,
    }


def _plot_budget_metric_grid(rows: Sequence[Dict], figure_dir: Path) -> None:
    for metric in BUDGET_METRICS:
        metric_rows = [row for row in rows if row["metric"] == metric]
        if not metric_rows:
            continue
        plt.figure(figsize=(8, 5))
        for series in sorted(set(row["series"] for row in metric_rows)):
            items = sorted([row for row in metric_rows if row["series"] == series], key=lambda row: row["x"])
            x = [row["x"] for row in items]
            y = [row["y"] for row in items]
            yerr = [row.get("y_std", 0.0) for row in items]
            plt.errorbar(x, y, yerr=yerr, marker="o", linewidth=2, capsize=3, label=series)
        plt.xlabel("Seed budget")
        plt.ylabel(metric)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figure_dir / f"budget_{metric}.png", dpi=220)
        plt.close()


def _plot_time_metric_grid(rows: Sequence[Dict], figure_dir: Path) -> None:
    for metric in TIME_METRICS:
        metric_rows = [row for row in rows if row["metric"] == metric]
        if not metric_rows:
            continue
        plt.figure(figsize=(8, 5))
        for series in sorted(set(row["series"] for row in metric_rows)):
            items = sorted([row for row in metric_rows if row["series"] == series], key=lambda row: row["x"])
            plt.plot([row["x"] for row in items], [row["y"] for row in items], marker="o", linewidth=2, label=series)
        plt.xlabel("Propagation step")
        plt.ylabel(metric)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figure_dir / f"time_{metric}.png", dpi=220)
        plt.close()


def _plot_training_metric_grid(rows: Sequence[Dict], figure_dir: Path) -> None:
    for metric in TRAINING_METRICS:
        metric_rows = [row for row in rows if row["metric"] == metric]
        if not metric_rows:
            continue
        plt.figure(figsize=(8, 5))
        for series in sorted(set(row["series"] for row in metric_rows)):
            items = sorted([row for row in metric_rows if row["series"] == series], key=lambda row: row["x"])
            plt.plot([row["x"] for row in items], [row["y"] for row in items], marker="o", linewidth=2, label=series)
        plt.xlabel("Training episode")
        plt.ylabel(metric)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figure_dir / f"training_{metric}.png", dpi=220)
        plt.close()


def _plot_ablation_bars(rows: Sequence[Dict], figure_dir: Path) -> None:
    for metric in ABLATION_METRICS:
        metric_rows = [row for row in rows if row["metric"] == metric]
        if not metric_rows:
            continue
        labels = list(dict.fromkeys(row["x_label"] for row in metric_rows))
        values = []
        errors = []
        for label in labels:
            label_values = np.array([float(row["y"]) for row in metric_rows if row["x_label"] == label], dtype=np.float64)
            values.append(float(label_values.mean()))
            errors.append(float(label_values.std(ddof=1)) if label_values.size > 1 else 0.0)
        x = np.arange(len(labels))
        plt.figure(figsize=(max(8, len(labels) * 1.1), 5))
        plt.bar(x, values, yerr=errors, capsize=3)
        plt.xticks(x, labels, rotation=25, ha="right")
        plt.xlabel("Ablation variant")
        plt.ylabel(metric)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(figure_dir / f"ablation_{metric}.png", dpi=220)
        plt.close()
