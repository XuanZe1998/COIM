# PE-PPO-SEP-CBC Experiments

This directory contains a complete implementation of the paper method:

- Algorithm 1: dynamic competitive opinion propagation with signed edges, soft conflict, trust plasticity and normalized multi-objective reward.
- Algorithm 2: PE-PPO training with SEP opponent prediction, mixed KL regularization and online rollout.
- Algorithm 3: community decomposition with CBC boundary compensation.
- Baselines, ablations, budget curves, time curves, repeated random seeds and significance tests.

Run a CPU smoke test:

```bash
python Algorithm-2/experiments/run_experiments.py --mode quick
```

Run the main training protocol:

```bash
python Algorithm-2/experiments/run_experiments.py --mode train --config Algorithm-2/experiments/config.yaml
```

Run all repeated budget experiments:

```bash
python Algorithm-2/experiments/run_experiments.py --mode full --config Algorithm-2/experiments/config.yaml
```

Run ablations:

```bash
python Algorithm-2/experiments/run_experiments.py --mode ablation --config Algorithm-2/experiments/config.yaml
```

Every run writes both raw metrics and plot-ready x/y data:

- `plot_data/budget_curves_xy.csv`: one row per method, budget and metric. Use `x_name=budget`, `x` as the x-axis and `y` as the y-axis.
- `plot_data/budget_curves_summary_xy.csv`: mean/std version for paper curves; `y_std` is the error bar.
- `plot_data/time_curves_xy.csv`: propagation step curves; use `x_name=step`.
- `plot_data/training_curves_xy.csv`: training episode curves; use `x_name=episode`.
- `plot_data/ablation_xy.csv` and `plot_data/ablation_summary_xy.csv`: ablation bar-chart data; `x_label` is the method name.
- `plot_data/all_xy.csv`: all plot data merged into a single long table.
- `figures/*.png`: figures generated automatically from the same x/y tables.
