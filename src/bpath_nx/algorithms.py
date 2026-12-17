"""NetworkX-compatible shortest-path, isochrone, ego-graph, and Voronoi algorithms."""

from __future__ import annotations

import networkx as nx
from bpath_nx.graph import BpathGraph


def _as_bpath_graph(G) -> BpathGraph:
    if isinstance(G, BpathGraph):
        return G
    return BpathGraph(G)


def _lookup_node(bg: BpathGraph, node) -> int | None:
    try:
        return bg.node_to_idx.get(node)
    except TypeError:
        return None


def _resolve_node(bg: BpathGraph, node, label: str = "Node") -> int:
    idx = _lookup_node(bg, node)
    if idx is None:
        raise nx.NodeNotFound(f"{label} {node!r} not in graph")
    return idx


def _resolve_sources(bg: BpathGraph, sources) -> list[int]:
    src_list = list(sources)
    if not src_list:
        raise ValueError("sources must not be empty")
    seen: set[int] = set()
    out: list[int] = []
    for s in src_list:
        idx = _lookup_node(bg, s)
        if idx is None:
            raise nx.NodeNotFound(f"Node {s!r} not found in graph")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _check_weight(weight) -> None:
    if callable(weight):
        raise NotImplementedError(
            "bpath backend does not support callable weight functions"
        )


def single_source_dijkstra_path_length(
    G, source, cutoff=None, weight="weight"
) -> dict:
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(weight)
    return csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, False)


def single_source_dijkstra_path(
    G, source, cutoff=None, weight="weight"
) -> dict:
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(weight)
    _, paths = csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, True)
    return paths


def single_source_dijkstra(
    G, source, target=None, cutoff=None, weight="weight"
):
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")

    if target is not None:
        if target == source:
            return (0.0, [source])
        csr = bg.get_csr(weight)
        t_idx = _lookup_node(bg, target)
        if t_idx is None:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        res = csr.shortest_path_p2p(bg.nodes, s_idx, t_idx, cutoff)
        if res is None:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        return res

    csr = bg.get_csr(weight)
    return csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, True)


def multi_source_dijkstra_path_length(
    G, sources, cutoff=None, weight="weight"
) -> dict:
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, sources)
    csr = bg.get_csr(weight)
    return csr.solve(bg.nodes, s_idxs, cutoff, None, False, False, False)


def multi_source_dijkstra_path(
    G, sources, cutoff=None, weight="weight"
) -> dict:
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, sources)
    csr = bg.get_csr(weight)
    _, paths = csr.solve(bg.nodes, s_idxs, cutoff, None, False, False, True)
    return paths


def multi_source_dijkstra(
    G, sources, target=None, cutoff=None, weight="weight"
):
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, sources)

    if target is not None:
        t_idx = _lookup_node(bg, target)
        if t_idx is not None and t_idx in s_idxs:
            return (0.0, [target])
        csr = bg.get_csr(weight)
        if t_idx is None:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        res = csr.shortest_path_multi_p2p(bg.nodes, s_idxs, t_idx, cutoff)
        if res is None:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        return res

    csr = bg.get_csr(weight)
    return csr.solve(bg.nodes, s_idxs, cutoff, None, False, False, True)


def dijkstra_path(G, source, target, weight="weight") -> list:
    _, path = single_source_dijkstra(G, source, target=target, weight=weight)
    return path


def dijkstra_path_length(G, source, target, weight="weight") -> float:
    length, _ = single_source_dijkstra(G, source, target=target, weight=weight)
    return length


def _validate_shortest_path_args(source, weight, method) -> None:
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")
    if weight is not None and method != "dijkstra":
        raise NotImplementedError(
            f"bpath shortest_path does not support method={method!r}"
        )
    _check_weight(weight)
    if source is None:
        raise NotImplementedError("bpath shortest_path requires a source node")


def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    _validate_shortest_path_args(source, weight, method)
    bg = _as_bpath_graph(G)
    if target is not None:
        _resolve_node(bg, source, "Source")
        _resolve_node(bg, target, "Target")
        return dijkstra_path(bg, source, target, weight=weight)
    return single_source_dijkstra_path(bg, source, weight=weight)


def shortest_path_length(G, source=None, target=None, weight=None, method="dijkstra"):
    _validate_shortest_path_args(source, weight, method)
    bg = _as_bpath_graph(G)
    if target is not None:
        _resolve_node(bg, source, "Source")
        if weight is None:
            _resolve_node(bg, target, "Target")
        return dijkstra_path_length(bg, source, target, weight=weight)
    return single_source_dijkstra_path_length(bg, source, weight=weight)


def ego_graph(G, n, radius=1, center=True, undirected=False, distance=None):
    _check_weight(distance)
    bg = _as_bpath_graph(G)
    orig = bg.to_networkx()
    if undirected and orig.is_directed():
        if distance is not None:
            # Copy preserves NetworkX to_undirected() reciprocal-edge attribute resolution.
            work_bg = BpathGraph(orig.to_undirected())
        else:
            work_bg = BpathGraph(orig.to_undirected(as_view=True))
    else:
        work_bg = bg
    c_idx = _resolve_node(work_bg, n, "Source")
    csr = work_bg.get_csr(distance)
    in_ball = csr.ego_nodes(work_bg.nodes, c_idx, float(radius))
    if not center:
        in_ball = [v for v in in_ball if v != n]
    return orig.subgraph(in_ball).copy()


def voronoi(G, seeds, max_cost=None, weight="weight") -> tuple[dict, dict]:
    """Single-pass exact multi-source shortest-path Voronoi catchment partitioning.

    Returns ``(nearest_seed, distances)`` mapping each reachable node (within
    ``max_cost`` if given) to its closest seed and exact shortest distance.
    """
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, seeds)
    csr = bg.get_csr(weight)
    return csr.voronoi(bg.nodes, s_idxs, max_cost)
