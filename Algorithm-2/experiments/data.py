from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np

from .config import COIMConfig
from .utils import min_max


@dataclass(frozen=True)
class EdgeRecord:
    src: int
    dst: int
    weight: float
    timestamp: float


@dataclass
class GraphSnapshot:
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_weight: np.ndarray
    edge_interaction: np.ndarray
    in_neighbors: List[np.ndarray]
    in_weights: List[np.ndarray]
    in_interactions: List[np.ndarray]
    communities: List[np.ndarray]
    membership: np.ndarray
    boundary_mask: np.ndarray
    boundary_strength: np.ndarray
    degree: np.ndarray
    in_degree: np.ndarray
    out_degree: np.ndarray
    weighted_in: np.ndarray
    weighted_out: np.ndarray
    centrality: np.ndarray
    bridge_score: np.ndarray
    size_shares: np.ndarray
    positive_edge_ratio: float
    negative_edge_ratio: float

    @property
    def num_nodes(self) -> int:
        return int(self.membership.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.shape[0])


@dataclass
class DynamicGraphData:
    split_name: str
    node_ids: np.ndarray
    snapshots: List[GraphSnapshot]
    initial_opinions: np.ndarray
    raw_edge_count: int
    time_range: Tuple[float, float]

    @property
    def num_nodes(self) -> int:
        return int(self.node_ids.shape[0])

    @property
    def num_snapshots(self) -> int:
        return len(self.snapshots)


def load_dataset_splits(cfg: COIMConfig) -> Dict[str, DynamicGraphData]:
    path = cfg.resolved_dataset_path(Path(__file__).resolve().parents[1])
    selected_nodes = _select_active_nodes(path, cfg.max_nodes)
    raw_edges, node_ids = _read_edges(path, selected_nodes)
    if not raw_edges:
        raise RuntimeError(f"no usable edges after filtering dataset: {path}")
    raw_edges.sort(key=lambda item: item.timestamp)
    train_edges, valid_edges, test_edges = _time_split(raw_edges, cfg)
    return {
        "train": build_dynamic_graph(train_edges, node_ids, cfg, "train"),
        "valid": build_dynamic_graph(valid_edges, node_ids, cfg, "valid"),
        "test": build_dynamic_graph(test_edges, node_ids, cfg, "test"),
    }


def build_dynamic_graph(
    edges: Sequence[EdgeRecord],
    node_ids: np.ndarray,
    cfg: COIMConfig,
    split_name: str,
) -> DynamicGraphData:
    if len(edges) == 0:
        raise RuntimeError(f"{split_name} split has no edges")
    chunks = np.array_split(np.arange(len(edges)), max(1, min(cfg.num_snapshots, len(edges))))
    cumulative: Dict[Tuple[int, int], Tuple[float, int]] = {}
    snapshots: List[GraphSnapshot] = []
    previous_communities: List[np.ndarray] | None = None

    for snap_idx, chunk in enumerate(chunks):
        for edge_idx in chunk.tolist():
            edge = edges[edge_idx]
            key = (edge.src, edge.dst)
            weight_sum, count = cumulative.get(key, (0.0, 0))
            cumulative[key] = (weight_sum + edge.weight, count + 1)
        reuse = (
            previous_communities
            if previous_communities is not None and snap_idx % max(cfg.community_update_interval, 1) != 0
            else None
        )
        snapshot = _snapshot_from_cumulative(cumulative, len(node_ids), cfg, reuse)
        previous_communities = snapshot.communities
        snapshots.append(snapshot)

    while len(snapshots) < cfg.horizon:
        snapshots.append(snapshots[-1])
    initial = _initial_opinions(edges, len(node_ids))
    time_range = (float(edges[0].timestamp), float(edges[-1].timestamp))
    return DynamicGraphData(
        split_name=split_name,
        node_ids=node_ids,
        snapshots=snapshots,
        initial_opinions=initial,
        raw_edge_count=len(edges),
        time_range=time_range,
    )


def dataset_statistics(graphs: Dict[str, DynamicGraphData]) -> List[Dict[str, float | int | str]]:
    rows: List[Dict[str, float | int | str]] = []
    for split, graph in graphs.items():
        final = graph.snapshots[-1]
        rows.append(
            {
                "split": split,
                "nodes": graph.num_nodes,
                "raw_edges": graph.raw_edge_count,
                "snapshot_edges": final.num_edges,
                "snapshots": graph.num_snapshots,
                "communities": len(final.communities),
                "boundary_nodes": int(final.boundary_mask.sum()),
                "boundary_ratio": round(float(final.boundary_mask.mean()), 6),
                "positive_edge_ratio": round(final.positive_edge_ratio, 6),
                "negative_edge_ratio": round(final.negative_edge_ratio, 6),
                "time_start": graph.time_range[0],
                "time_end": graph.time_range[1],
            }
        )
    return rows


def _select_active_nodes(path: Path, max_nodes: int) -> set[int]:
    activity: Dict[int, int] = {}
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 4 or not _looks_numeric(row[0]):
                continue
            src, dst = int(row[0]), int(row[1])
            activity[src] = activity.get(src, 0) + 1
            activity[dst] = activity.get(dst, 0) + 1
    ordered = sorted(activity.items(), key=lambda item: (-item[1], item[0]))
    if max_nodes > 0:
        ordered = ordered[:max_nodes]
    return {node for node, _ in ordered}


def _read_edges(path: Path, selected_nodes: set[int]) -> Tuple[List[EdgeRecord], np.ndarray]:
    raw_rows: List[Tuple[int, int, float, float]] = []
    max_abs_rating = 1.0
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 4 or not _looks_numeric(row[0]):
                continue
            src, dst = int(row[0]), int(row[1])
            if src not in selected_nodes or dst not in selected_nodes:
                continue
            rating = float(row[2])
            ts = float(row[3])
            max_abs_rating = max(max_abs_rating, abs(rating))
            raw_rows.append((src, dst, rating, ts))

    node_ids = np.array(sorted(selected_nodes), dtype=np.int64)
    node_to_idx = {int(node_id): idx for idx, node_id in enumerate(node_ids.tolist())}
    edges = [
        EdgeRecord(
            src=node_to_idx[src],
            dst=node_to_idx[dst],
            weight=float(np.clip(rating / max(max_abs_rating, 1.0), -1.0, 1.0)),
            timestamp=ts,
        )
        for src, dst, rating, ts in raw_rows
    ]
    return edges, node_ids


def _time_split(edges: Sequence[EdgeRecord], cfg: COIMConfig) -> Tuple[List[EdgeRecord], List[EdgeRecord], List[EdgeRecord]]:
    n_edges = len(edges)
    train_end = max(1, int(round(n_edges * cfg.train_ratio)))
    valid_end = max(train_end + 1, int(round(n_edges * (cfg.train_ratio + cfg.valid_ratio))))
    valid_end = min(valid_end, n_edges - 1)
    return list(edges[:train_end]), list(edges[train_end:valid_end]), list(edges[valid_end:])


def _snapshot_from_cumulative(
    cumulative_edges: Dict[Tuple[int, int], Tuple[float, int]],
    num_nodes: int,
    cfg: COIMConfig,
    reused_communities: List[np.ndarray] | None,
) -> GraphSnapshot:
    edge_items = sorted(cumulative_edges.items())
    max_count = max((count for _, (_, count) in edge_items), default=1)
    edge_src = np.array([src for (src, _), _ in edge_items], dtype=np.int64)
    edge_dst = np.array([dst for (_, dst), _ in edge_items], dtype=np.int64)
    edge_weight = np.array([weight_sum / count for _, (weight_sum, count) in edge_items], dtype=np.float32)
    edge_interaction = np.array([count / max_count for _, (_, count) in edge_items], dtype=np.float32)
    if not cfg.use_signed_edges:
        edge_weight = np.abs(edge_weight)

    in_maps: List[List[Tuple[int, float, float]]] = [[] for _ in range(num_nodes)]
    out_degree_raw = np.zeros(num_nodes, dtype=np.float32)
    in_degree_raw = np.zeros(num_nodes, dtype=np.float32)
    weighted_in_raw = np.zeros(num_nodes, dtype=np.float32)
    weighted_out_raw = np.zeros(num_nodes, dtype=np.float32)
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))

    for src, dst, weight, interaction in zip(edge_src, edge_dst, edge_weight, edge_interaction):
        src_i, dst_i = int(src), int(dst)
        weight_f = float(weight)
        in_maps[dst_i].append((src_i, weight_f, float(interaction)))
        out_degree_raw[src_i] += 1.0
        in_degree_raw[dst_i] += 1.0
        weighted_out_raw[src_i] += abs(weight_f)
        weighted_in_raw[dst_i] += abs(weight_f)
        if graph.has_edge(src_i, dst_i):
            graph[src_i][dst_i]["weight"] += abs(weight_f) + 0.05 * float(interaction)
        else:
            graph.add_edge(src_i, dst_i, weight=abs(weight_f) + 0.05 * float(interaction))

    if reused_communities is None:
        communities = _detect_communities(graph, cfg.target_communities, cfg.seed)
    else:
        communities = [group.copy() for group in reused_communities]
    membership = np.zeros(num_nodes, dtype=np.int64)
    for cid, nodes in enumerate(communities):
        membership[nodes] = cid

    boundary_mask = np.zeros(num_nodes, dtype=np.float32)
    boundary_strength = np.zeros(num_nodes, dtype=np.float32)
    for node in range(num_nodes):
        neighbors = list(graph.neighbors(node))
        if not neighbors:
            continue
        cross = sum(1 for nbr in neighbors if membership[nbr] != membership[node])
        if cross:
            boundary_mask[node] = 1.0
            boundary_strength[node] = cross / len(neighbors)

    degree_raw = np.array([float(graph.degree(node, weight="weight")) for node in range(num_nodes)], dtype=np.float32)
    centrality = _pagerank_or_degree(graph, degree_raw)
    bridge_score = min_max(boundary_strength * (centrality + 0.1) * (degree_raw + 0.1))

    in_neighbors: List[np.ndarray] = []
    in_weights: List[np.ndarray] = []
    in_interactions: List[np.ndarray] = []
    for node in range(num_nodes):
        incoming = in_maps[node]
        in_neighbors.append(np.array([item[0] for item in incoming], dtype=np.int64))
        in_weights.append(np.array([item[1] for item in incoming], dtype=np.float32))
        in_interactions.append(np.array([item[2] for item in incoming], dtype=np.float32))

    pos_ratio = float((edge_weight > 0).mean()) if edge_weight.size else 0.0
    neg_ratio = float((edge_weight < 0).mean()) if edge_weight.size else 0.0
    size_shares = np.array([len(group) / max(num_nodes, 1) for group in communities], dtype=np.float32)

    return GraphSnapshot(
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_weight=edge_weight,
        edge_interaction=edge_interaction,
        in_neighbors=in_neighbors,
        in_weights=in_weights,
        in_interactions=in_interactions,
        communities=communities,
        membership=membership,
        boundary_mask=boundary_mask,
        boundary_strength=boundary_strength,
        degree=min_max(degree_raw),
        in_degree=min_max(in_degree_raw),
        out_degree=min_max(out_degree_raw),
        weighted_in=min_max(weighted_in_raw),
        weighted_out=min_max(weighted_out_raw),
        centrality=centrality,
        bridge_score=bridge_score,
        size_shares=size_shares,
        positive_edge_ratio=pos_ratio,
        negative_edge_ratio=neg_ratio,
    )


def _detect_communities(graph: nx.Graph, target_count: int, seed: int) -> List[np.ndarray]:
    if graph.number_of_edges() == 0:
        return _fallback_partition(graph.number_of_nodes(), target_count)
    try:
        groups = _leiden_communities(graph, seed)
    except Exception:
        try:
            groups = list(nx.community.louvain_communities(graph, weight="weight", seed=seed))
        except Exception:
            groups = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    if not groups:
        return _fallback_partition(graph.number_of_nodes(), target_count)
    communities = [np.array(sorted(group), dtype=np.int64) for group in groups if len(group)]
    if target_count > 0 and len(communities) > target_count:
        communities = _compress_communities(communities, target_count)
    return communities


def _leiden_communities(graph: nx.Graph, seed: int) -> List[set[int]]:
    """Use Leiden when optional igraph/leidenalg dependencies are installed."""

    import igraph as ig  # type: ignore
    import leidenalg  # type: ignore

    node_count = graph.number_of_nodes()
    edges = [(int(src), int(dst)) for src, dst in graph.edges()]
    weights = [float(graph[src][dst].get("weight", 1.0)) for src, dst in graph.edges()]
    ig_graph = ig.Graph(n=node_count, edges=edges, directed=False)
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        seed=seed,
    )
    return [set(int(node) for node in community) for community in partition]


def _compress_communities(groups: Sequence[np.ndarray], target_count: int) -> List[np.ndarray]:
    groups = sorted([group.copy() for group in groups], key=len, reverse=True)
    buckets = [group.tolist() for group in groups[:target_count]]
    for group in groups[target_count:]:
        idx = min(range(len(buckets)), key=lambda item: len(buckets[item]))
        buckets[idx].extend(group.tolist())
    return [np.array(sorted(set(bucket)), dtype=np.int64) for bucket in buckets if bucket]


def _fallback_partition(num_nodes: int, target_count: int) -> List[np.ndarray]:
    target_count = max(1, min(target_count, max(num_nodes, 1)))
    return [chunk.astype(np.int64) for chunk in np.array_split(np.arange(num_nodes), target_count) if len(chunk)]


def _pagerank_or_degree(graph: nx.Graph, degree_raw: np.ndarray) -> np.ndarray:
    if graph.number_of_edges() == 0:
        return min_max(degree_raw)
    try:
        ranks = nx.pagerank(graph, weight="weight", max_iter=200)
        out = np.array([float(ranks.get(node, 0.0)) for node in range(graph.number_of_nodes())], dtype=np.float32)
        return min_max(out)
    except Exception:
        return min_max(degree_raw)


def _initial_opinions(edges: Sequence[EdgeRecord], num_nodes: int) -> np.ndarray:
    inflow = np.zeros(num_nodes, dtype=np.float32)
    count = np.zeros(num_nodes, dtype=np.float32)
    for edge in edges:
        inflow[edge.dst] += float(edge.weight)
        count[edge.dst] += 1.0
    base = inflow / np.maximum(count, 1.0)
    return np.tanh(base).astype(np.float32)


def _looks_numeric(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False
