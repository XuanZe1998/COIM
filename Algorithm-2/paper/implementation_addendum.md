# PE-PPO-SEP-CBC 工程实现补充说明

本文档用于补充 `意见最大化SCI一区方法与实验完善稿.docx` 与 `Algorithm-2/experiments` 成品代码之间的复现约定。

1. 数据集固定使用 `Algorithm-2/datasets/soc-sign-bitcoinotc.csv`。记录格式为 `(source, target, rating, timestamp)`，代码会将 `rating` 按最大绝对值归一化到 `[-1, 1]`，并按时间顺序划分 train/valid/test。

2. 社区发现优先调用 Leiden。若本机未安装 `igraph` 与 `leidenalg`，工程自动回退到 NetworkX Louvain；若 Louvain 不可用，再回退到 greedy modularity。论文中可表述为“Leiden/Louvain 类模块度优化社区发现，主实验优先 Leiden，工程复现提供 Louvain 回退”。

3. Algorithm 1 已实现为 `experiments/environment.py`，包含带符号边连续意见传播、信任敏感度、曝光衰减可塑性、双方同轮选择的 soft conflict、non-repeat selection 与归一化多目标奖励。

4. Algorithm 2 已实现为 `experiments/agent.py` 与 `experiments/models.py`，包含 signed graph encoder、SEP、PE-PPO、GAE、PPO clipping、SEP BCE/CE/ranking/smooth loss、prediction-aware mixed KL、CBC meta loss。

5. Algorithm 3 已实现为策略选点阶段的 community quota 与 CBC boundary compensation。代码支持 `w/o SEP`、`w/o mix-KL`、`w/o CBC`、`w/o fairness`、`w/o signed edge`、`global-only PPO` 与 `community-only PPO` 消融。

6. 实验入口为：

```bash
python Algorithm-2/experiments/run_experiments.py --mode train --config Algorithm-2/experiments/config.yaml
python Algorithm-2/experiments/run_experiments.py --mode full --config Algorithm-2/experiments/config.yaml
python Algorithm-2/experiments/run_experiments.py --mode ablation --config Algorithm-2/experiments/config.yaml
```

7. 输出文件包括 `dataset_stats.csv`、`training_history_all.csv`、`pe_ppo_sep_cbc_results.csv`、`baseline_comparison.csv`、`ablation.csv`、`significance.csv`、预算曲线与时间曲线图片，以及训练后的 `pe_ppo_sep_cbc.pt`。
