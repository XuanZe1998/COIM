from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from .data import GraphSnapshot


def opinion_metrics(opinions: np.ndarray, snapshot: GraphSnapshot, active_mask: np.ndarray | None = None) -> Dict[str, float]:
    if active_mask is not None:
        values = opinions[active_mask.astype(bool)]
    else:
        values = opinions
    if values.size == 0:
        positive = negative = net = mean = std = 0.0
    else:
        positive = float(np.maximum(values, 0.0).sum())
        negative = float(np.maximum(-values, 0.0).sum())
        net = positive - negative
        mean = float(values.mean())
        std = float(values.std())
    return {
        "positive_score": positive,
        "negative_score": negative,
        "net_opinion_score": net,
        "mean_opinion": mean,
        "std_opinion": std,
        "fairness_deviation": fairness_deviation(opinions, snapshot),
        "active_nodes": float(active_mask.sum()) if active_mask is not None else float(len(opinions)),
    }


def fairness_deviation(opinions: np.ndarray, snapshot: GraphSnapshot) -> float:
    positive = np.maximum(opinions, 0.0)
    community_values = np.zeros(len(snapshot.communities), dtype=np.float32)
    for cid, group in enumerate(snapshot.communities):
        community_values[cid] = float(positive[group].sum()) / max(len(group), 1)
    global_value = float(positive.sum()) / max(len(opinions), 1)
    return float(np.abs(community_values - global_value).sum() / max(len(community_values), 1))


def normalized_reward(value: float, scale: float) -> float:
    return float(np.tanh(value / max(scale, 1.0e-8)))


def sep_quality(pred: np.ndarray, target_mask: np.ndarray, k: int) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target_mask, dtype=np.int32)
    k = max(1, min(k, pred.size))
    top_idx = np.argpartition(-pred, k - 1)[:k]
    target_idx = np.flatnonzero(target)
    hits = len(set(top_idx.tolist()) & set(target_idx.tolist()))
    recall = hits / max(len(target_idx), 1)
    precision = hits / k
    auc = 0.5
    if len(np.unique(target)) > 1:
        try:
            auc = float(roc_auc_score(target, pred))
        except ValueError:
            auc = 0.5
    ndcg = ndcg_at_k(pred, target, k)
    return {
        "sep_acc_at_k": float(precision),
        "sep_recall_at_k": float(recall),
        "sep_auc": auc,
        "sep_ndcg_at_k": ndcg,
    }


def ndcg_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    order = np.argsort(-scores)[:k]
    gains = labels[order].astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    dcg = float((gains * discounts).sum())
    ideal = np.sort(labels.astype(np.float64))[::-1][:k]
    idcg = float((ideal * discounts[: ideal.size]).sum())
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def summarize_repeated(rows: List[Dict], group_keys: Sequence[str], metric_keys: Sequence[str]) -> List[Dict]:
    grouped: Dict[tuple, List[Dict]] = {}
    for row in rows:
        key = tuple(row[item] for item in group_keys)
        grouped.setdefault(key, []).append(row)
    out: List[Dict] = []
    for key, items in grouped.items():
        row = {name: value for name, value in zip(group_keys, key)}
        row["runs"] = len(items)
        for metric in metric_keys:
            values = np.array([float(item[metric]) for item in items if metric in item], dtype=np.float64)
            if values.size == 0:
                continue
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        out.append(row)
    return out


def paired_significance(
    rows: List[Dict],
    method_key: str,
    metric_key: str,
    seed_key: str = "seed",
    budget_key: str = "budget",
    reference_method: str = "PE-PPO-SEP-CBC",
) -> List[Dict[str, float | str | int]]:
    by_method: Dict[str, Dict[tuple, float]] = {}
    for row in rows:
        key = (row.get(seed_key), row.get(budget_key))
        by_method.setdefault(str(row[method_key]), {})[key] = float(row[metric_key])
    reference = by_method.get(reference_method, {})
    out: List[Dict[str, float | str | int]] = []
    for method, values in by_method.items():
        if method == reference_method:
            continue
        shared = sorted(set(reference) & set(values))
        if len(shared) < 2:
            continue
        ref_vals = np.array([reference[key] for key in shared], dtype=np.float64)
        cmp_vals = np.array([values[key] for key in shared], dtype=np.float64)
        try:
            t_stat, p_value = stats.ttest_rel(ref_vals, cmp_vals)
        except Exception:
            t_stat, p_value = np.nan, np.nan
        try:
            w_stat, w_p = stats.wilcoxon(ref_vals, cmp_vals)
        except Exception:
            w_stat, w_p = np.nan, np.nan
        out.append(
            {
                "reference": reference_method,
                "method": method,
                "pairs": len(shared),
                "mean_diff": float((ref_vals - cmp_vals).mean()),
                "paired_t": float(t_stat),
                "paired_t_p": float(p_value),
                "wilcoxon": float(w_stat),
                "wilcoxon_p": float(w_p),
            }
        )
    return out
