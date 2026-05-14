from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np

from coim.config import Config


@dataclass
class GraphSnapshot:
    # 一个时间快照下的图结构、社区结构和节点统计特征。
    in_neighbors: List[np.ndarray]
    in_weights: List[np.ndarray]
    in_interactions: List[np.ndarray]
    undirected_neighbors: List[np.ndarray]
    undirected_edge_features: List[np.ndarray]
    communities: List[np.ndarray]
    membership: np.ndarray
    boundary_mask: np.ndarray
    boundary_strength: np.ndarray
    degrees: np.ndarray
    centrality: np.ndarray
    interaction_strength: np.ndarray
    size_shares: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.in_neighbors)


@dataclass
class DynamicGraphData:
    # 完整动态图数据：节点映射、多时刻快照、初始意见。
    node_ids: np.ndarray
    snapshots: List[GraphSnapshot]
    initial_opinions: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)


def load_dynamic_graph(cfg: Config) -> DynamicGraphData:
    # 从真实数据集构建动态图。流程是：
    # 1. 选活跃节点子图；
    # 2. 读取并按时间排序边；
    # 3. 逐步累积生成多个时间快照；
    # 4. 估计节点初始意见。
    path = Path(cfg.dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")

    selected_nodes = _select_nodes(path, cfg.max_nodes)
    raw_edges = _read_edges(path, selected_nodes)
    if not raw_edges:
        raise RuntimeError("dataset does not contain usable edges after node filtering")

    raw_edges.sort(key=lambda item: item[3])
    node_ids = np.array(sorted(selected_nodes), dtype=np.int32)
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids.tolist())}
    indexed_edges = [(node_to_idx[s], node_to_idx[t], rating, ts) for s, t, rating, ts in raw_edges]
    snapshots = _build_snapshots(indexed_edges, len(node_ids), cfg)
    initial_opinions = _build_initial_opinions(indexed_edges, len(node_ids))
    return DynamicGraphData(node_ids=node_ids, snapshots=snapshots, initial_opinions=initial_opinions)


def _select_nodes(path: Path, max_nodes: int) -> set[int]:
    # 用节点总交互次数近似活跃度，只保留最活跃的前 max_nodes 个节点。
    activity: Dict[int, int] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        reader = csv.reader(handle)
        for source, target, *_ in reader:
            src = int(source)
            dst = int(target)
            activity[src] = activity.get(src, 0) + 1
            activity[dst] = activity.get(dst, 0) + 1

    ordered = sorted(activity.items(), key=lambda item: (-item[1], item[0]))
    if max_nodes and max_nodes < len(ordered):
        ordered = ordered[:max_nodes]
    return {node for node, _ in ordered}


def _read_edges(path: Path, selected_nodes: set[int]) -> List[Tuple[int, int, float, float]]:
    # 只读取子图内部的边，并把原始评分缩放到 [-1, 1] 附近。
    edges: List[Tuple[int, int, float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        reader = csv.reader(handle)
        for source, target, rating, timestamp in reader:
            src = int(source)
            dst = int(target)
            if src not in selected_nodes or dst not in selected_nodes:
                continue
            edges.append((src, dst, float(rating) / 10.0, float(timestamp)))
    return edges


def _build_snapshots(edges: Sequence[Tuple[int, int, float, float]], num_nodes: int, cfg: Config) -> List[GraphSnapshot]:
    # 按时间顺序分块，每个快照都累积此前所有历史边，形成演化中的动态图。
    chunk_count = max(1, min(cfg.num_snapshots, len(edges)))
    chunks = np.array_split(np.arange(len(edges)), chunk_count)
    cumulative: Dict[Tuple[int, int], Tuple[float, int]] = {}
    snapshots: List[GraphSnapshot] = []

    for chunk in chunks:
        for edge_idx in chunk.tolist():
            src, dst, rating, _ = edges[edge_idx]
            key = (src, dst)
            current_sum, current_count = cumulative.get(key, (0.0, 0))
            cumulative[key] = (current_sum + rating, current_count + 1)
        snapshots.append(_build_snapshot_from_edges(cumulative, num_nodes, cfg))

    while len(snapshots) < cfg.episode_len:
        # 若快照数不足一个 episode，就重复最后一个快照，避免训练期越界。
        snapshots.append(snapshots[-1])
    return snapshots


def _build_snapshot_from_edges(
    cumulative_edges: Dict[Tuple[int, int], Tuple[float, int]],
    num_nodes: int,
    cfg: Config,
) -> GraphSnapshot:
    # 将累计边转为一次可供模型使用的快照表示。
    in_maps: List[Dict[int, Tuple[float, int]]] = [dict() for _ in range(num_nodes)]
    undirected_maps: List[Dict[int, Tuple[float, int]]] = [dict() for _ in range(num_nodes)]
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))

    max_interaction = 1
    for (src, dst), (rating_sum, count) in cumulative_edges.items():
        # 有向图里保留 dst 的入邻居信息，用于后续意见传播。
        avg_rating = rating_sum / count
        max_interaction = max(max_interaction, count)
        in_maps[dst][src] = (avg_rating, count)

        prev = undirected_maps[src].get(dst, (0.0, 0))
        # 无向图只用于社区检测和边界节点识别，因此把双向关系合并。
        merged_score = 0.5 * (prev[0] + avg_rating) if prev[1] else avg_rating
        merged_count = prev[1] + count
        undirected_maps[src][dst] = (merged_score, merged_count)
        undirected_maps[dst][src] = (merged_score, merged_count)

    for src in range(num_nodes):
        for dst, (avg_rating, count) in undirected_maps[src].items():
            if src < dst:
                # 社区图边权同时考虑关系强度与交互频次。
                graph.add_edge(src, dst, weight=float(abs(avg_rating)) + 0.1 * count)

    communities = _detect_communities(graph, cfg.target_communities, cfg.seed)
    membership = np.zeros(num_nodes, dtype=np.int32)
    for cid, nodes in enumerate(communities):
        membership[nodes] = cid

    degrees = np.zeros(num_nodes, dtype=np.float32)
    centrality = np.zeros(num_nodes, dtype=np.float32)
    interaction_strength = np.zeros(num_nodes, dtype=np.float32)
    boundary_mask = np.zeros(num_nodes, dtype=np.float32)
    boundary_strength = np.zeros(num_nodes, dtype=np.float32)

    if graph.number_of_edges() > 0:
        # 度与 PageRank 都会作为节点结构特征输入策略网络。
        weighted_degree = dict(graph.degree(weight="weight"))
        max_degree = max(float(max(weighted_degree.values())), 1.0)
        for node, value in weighted_degree.items():
            degrees[node] = float(value) / max_degree
        try:
            pagerank = nx.pagerank(graph, weight="weight")
            max_rank = max(float(max(pagerank.values())), 1e-6)
            for node, value in pagerank.items():
                centrality[node] = float(value) / max_rank
        except Exception:
            centrality = degrees.copy()

    in_neighbors: List[np.ndarray] = []
    in_weights: List[np.ndarray] = []
    in_interactions: List[np.ndarray] = []
    undirected_neighbors: List[np.ndarray] = []
    undirected_edge_features: List[np.ndarray] = []

    for node in range(num_nodes):
        incoming = in_maps[node]
        if incoming:
            # 归一化后的交互次数作为传播时的额外放大项。
            src_nodes = np.fromiter(incoming.keys(), dtype=np.int32)
            weights = np.array([incoming[src][0] for src in src_nodes], dtype=np.float32)
            interactions = np.array([incoming[src][1] / max_interaction for src in src_nodes], dtype=np.float32)
            interaction_strength[node] = float(interactions.mean())
        else:
            src_nodes = np.empty(0, dtype=np.int32)
            weights = np.empty(0, dtype=np.float32)
            interactions = np.empty(0, dtype=np.float32)
        in_neighbors.append(src_nodes)
        in_weights.append(weights)
        in_interactions.append(interactions)

        neighbors = undirected_maps[node]
        if neighbors:
            nei_nodes = np.fromiter(neighbors.keys(), dtype=np.int32)
            edge_feat = np.array(
                [[neighbors[nbr][0], neighbors[nbr][1] / max_interaction] for nbr in nei_nodes],
                dtype=np.float32,
            )
            cross_mask = membership[nei_nodes] != membership[node]
            if np.any(cross_mask):
                # 跨社区邻居越多，越可能是边界桥接节点。
                boundary_mask[node] = 1.0
                boundary_strength[node] = float(cross_mask.mean())
        else:
            nei_nodes = np.empty(0, dtype=np.int32)
            edge_feat = np.empty((0, 2), dtype=np.float32)
        undirected_neighbors.append(nei_nodes)
        undirected_edge_features.append(edge_feat)

    size_shares = np.array([len(group) / max(num_nodes, 1) for group in communities], dtype=np.float32)
    return GraphSnapshot(
        in_neighbors=in_neighbors,
        in_weights=in_weights,
        in_interactions=in_interactions,
        undirected_neighbors=undirected_neighbors,
        undirected_edge_features=undirected_edge_features,
        communities=communities,
        membership=membership,
        boundary_mask=boundary_mask,
        boundary_strength=boundary_strength,
        degrees=degrees,
        centrality=centrality.astype(np.float32),
        interaction_strength=interaction_strength,
        size_shares=size_shares,
    )


def _detect_communities(graph: nx.Graph, target_count: int, seed: int) -> List[np.ndarray]:
    # 优先使用 Louvain；不可用时退化为 greedy modularity。
    if graph.number_of_edges() == 0:
        return _fallback_partition(graph.number_of_nodes(), target_count)

    if hasattr(nx.community, "louvain_communities"):
        groups = list(nx.community.louvain_communities(graph, seed=seed, weight="weight"))
    else:
        groups = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    if not groups:
        return _fallback_partition(graph.number_of_nodes(), target_count)

    groups = [np.array(sorted(group), dtype=np.int32) for group in groups]
    if target_count > 0 and len(groups) > target_count:
        groups = _compress_communities(groups, target_count)
    return groups


def _compress_communities(groups: Sequence[np.ndarray], target_count: int) -> List[np.ndarray]:
    # 若社区数量过多，将小社区并入较小桶，压缩到目标个数。
    ordered = sorted((group.copy() for group in groups), key=len, reverse=True)
    if len(ordered) <= target_count:
        return list(ordered)

    buckets = [ordered[idx].tolist() for idx in range(target_count)]
    for group in ordered[target_count:]:
        smallest = min(range(target_count), key=lambda idx: len(buckets[idx]))
        buckets[smallest].extend(group.tolist())
    return [np.array(sorted(bucket), dtype=np.int32) for bucket in buckets]


def _fallback_partition(num_nodes: int, target_count: int) -> List[np.ndarray]:
    # 无法正常检测社区时，做一个均匀切分，至少让后续模块有合法输入。
    target_count = max(1, target_count)
    nodes = np.arange(num_nodes, dtype=np.int32)
    return [chunk.astype(np.int32) for chunk in np.array_split(nodes, target_count) if len(chunk)]


def _build_initial_opinions(edges: Sequence[Tuple[int, int, float, float]], num_nodes: int) -> np.ndarray:
    # 用节点接收到的历史签名评分均值初始化其初始意见，再用 tanh 截断范围。
    signed_inflow = np.zeros(num_nodes, dtype=np.float32)
    counts = np.zeros(num_nodes, dtype=np.float32)
    for _, dst, rating, _ in edges:
        signed_inflow[dst] += float(rating)
        counts[dst] += 1.0
    base = signed_inflow / np.maximum(counts, 1.0)
    return np.tanh(base).astype(np.float32)
