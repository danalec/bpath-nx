"""NetworkX-compatible shortest-path, isochrone, ego-graph, and Voronoi algorithms."""

from __future__ import annotations

import networkx as nx
from bpath_nx.graph import BpathGraph


def _as_bpath_graph(G) -> BpathGraph:
    if isinstance(G, BpathGraph):
        return G
    return BpathGraph(G)


def _resolve_node(bg: BpathGraph, node, label: str = "Node") -> int:
    idx = bg.node_to_idx.get(node)
    if idx is None:
        raise nx.NodeNotFound(f"{label} {node!r} not in graph")
    return idx


def _resolve_sources(bg: BpathGraph, sources) -> list[int]:
    if not sources:
        raise ValueError("sources must not be empty")
    seen: set[int] = set()
    out: list[int] = []
    for s in sources:
        idx = bg.node_to_idx.get(s)
        if idx is None:
            raise nx.NodeNotFound(f"Source {s!r} not in graph")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def single_source_dijkstra_path_length(
    G, source, cutoff=None, weight="weight"
) -> dict:
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(weight)
    return csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, False)


def single_source_dijkstra_path(
    G, source, cutoff=None, weight="weight"
) -> dict:
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(weight)
    _, paths = csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, True)
    return paths


def single_source_dijkstra(
    G, source, target=None, cutoff=None, weight="weight"
):
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(weight)

    if target is not None:
        if target == source:
            if cutoff is not None and cutoff < 0:
                raise nx.NetworkXNoPath(f"No path to {target!r}.")
            return (0.0, [source])
        t_idx = bg.node_to_idx.get(target)
        if t_idx is None:
            raise nx.NodeNotFound(f"Target {target!r} not in graph")
        if cutoff is None:
            res = csr.shortest_path_p2p(bg.nodes, s_idx, t_idx)
            if res is None:
                raise nx.NetworkXNoPath(f"No path to {target!r}.")
            return res
        lengths, paths = csr.solve(bg.nodes, [s_idx], cutoff, [t_idx], True, False, True)
        if target not in lengths:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        return (lengths[target], paths[target])

    return csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, True)


def multi_source_dijkstra_path_length(
    G, sources, cutoff=None, weight="weight"
) -> dict:
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, list(sources))
    csr = bg.get_csr(weight)
    return csr.solve(bg.nodes, s_idxs, cutoff, None, False, False, False)


def multi_source_dijkstra_path(
    G, sources, cutoff=None, weight="weight"
) -> dict:
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, list(sources))
    csr = bg.get_csr(weight)
    _, paths = csr.solve(bg.nodes, s_idxs, cutoff, None, False, False, True)
    return paths


def multi_source_dijkstra(
    G, sources, target=None, cutoff=None, weight="weight"
):
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, list(sources))
    csr = bg.get_csr(weight)

    if target is not None:
        t_idx = bg.node_to_idx.get(target)
        if t_idx is None:
            raise nx.NodeNotFound(f"Target {target!r} not in graph")
        lengths, paths = csr.solve(bg.nodes, s_idxs, cutoff, [t_idx], True, False, True)
        if target not in lengths:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        return (lengths[target], paths[target])

    return csr.solve(bg.nodes, s_idxs, cutoff, None, False, False, True)


def dijkstra_path(G, source, target, weight="weight") -> list:
    _, path = single_source_dijkstra(G, source, target=target, weight=weight)
    return path


def dijkstra_path_length(G, source, target, weight="weight") -> float:
    length, _ = single_source_dijkstra(G, source, target=target, weight=weight)
    return length


def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    if source is not None and target is not None:
        return dijkstra_path(G, source, target, weight=weight)
    if source is not None:
        return single_source_dijkstra_path(G, source, weight=weight)
    raise NotImplementedError("bpath shortest_path requires a source node")


def shortest_path_length(G, source=None, target=None, weight=None, method="dijkstra"):
    if source is not None and target is not None:
        return dijkstra_path_length(G, source, target, weight=weight)
    if source is not None:
        return single_source_dijkstra_path_length(G, source, weight=weight)
    raise NotImplementedError("bpath shortest_path_length requires a source node")


def ego_graph(G, n, radius=1, center=True, undirected=False, distance=None):
    bg = _as_bpath_graph(G)
    orig = bg.to_networkx()
    if undirected and orig.is_directed():
        work_bg = BpathGraph(orig.to_undirected(as_view=True))
    else:
        work_bg = bg
    c_idx = _resolve_node(work_bg, n, "Node")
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
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, list(seeds))
    csr = bg.get_csr(weight)
    return csr.voronoi(bg.nodes, s_idxs, max_cost)
