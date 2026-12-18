"""NetworkX-compatible shortest-path, A*, bidirectional, ALT/Bi-ALT, road-routing, ego-graph, and Voronoi algorithms."""

from __future__ import annotations

import networkx as nx
from bpath_nx._bpath_ext import BpathProfileSet
from bpath_nx.graph import BpathGraph, Landmarks, TravelProfile, TurnTable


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
        raise nx.NodeNotFound(f"{label} {node} is not in G")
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


# ---- Dijkstra & Multi-Source Dijkstra --------------------------------------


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
        res = csr.shortest_path_p2p(bg.nodes, s_idx, t_idx, cutoff, True)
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
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    if target == source:
        return 0.0
    csr = bg.get_csr(weight)
    t_idx = _lookup_node(bg, target)
    if t_idx is None:
        raise nx.NetworkXNoPath(f"Node {target!r} not reachable from {source!r}")
    dist = csr.shortest_path_p2p(bg.nodes, s_idx, t_idx, None, False)
    if dist is None:
        raise nx.NetworkXNoPath(f"Node {target!r} not reachable from {source!r}")
    return dist


# ---- v0.2 Bidirectional, A*, Unweighted SSSP, and Reachability -------------


def bidirectional_dijkstra(G, source, target, weight="weight") -> tuple[float, list]:
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return (0.0, [source])
    csr = bg.get_csr(weight)
    res = csr.bidirectional_p2p(bg.nodes, s_idx, t_idx, True)
    if res is None:
        raise nx.NetworkXNoPath(f"No path between {source!r} and {target!r}.")
    return res


def bidirectional_shortest_path(G, source, target) -> list:
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return [source]
    csr = bg.get_csr(None)
    res = csr.bidirectional_p2p(bg.nodes, s_idx, t_idx, True)
    if res is None:
        raise nx.NetworkXNoPath(f"No path between {source!r} and {target!r}.")
    return res[1]


def astar_path(G, source, target, heuristic=None, weight="weight", *, cutoff=None) -> list:
    _check_weight(weight)
    if cutoff is not None and heuristic is not None:
        raise NotImplementedError(
            "bpath astar_path does not support cutoff combined with a custom heuristic"
        )
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return [source]
    csr = bg.get_csr(weight)
    if cutoff is not None:
        res = csr.shortest_path_p2p(bg.nodes, s_idx, t_idx, cutoff, True)
    else:
        res = csr.astar_p2p(bg.nodes, s_idx, t_idx, heuristic, True)
    if res is None:
        raise nx.NetworkXNoPath(f"Node {target!r} not reachable from {source!r}")
    return res[1]


def astar_path_length(
    G, source, target, heuristic=None, weight="weight", *, cutoff=None
) -> float:
    _check_weight(weight)
    if cutoff is not None and heuristic is not None:
        raise NotImplementedError(
            "bpath astar_path_length does not support cutoff combined with a custom heuristic"
        )
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return 0.0
    csr = bg.get_csr(weight)
    if cutoff is not None:
        dist = csr.shortest_path_p2p(bg.nodes, s_idx, t_idx, cutoff, False)
    else:
        dist = csr.astar_p2p(bg.nodes, s_idx, t_idx, heuristic, False)
    if dist is None:
        raise nx.NetworkXNoPath(f"Node {target!r} not reachable from {source!r}")
    return dist


def single_source_shortest_path(G, source, cutoff=None) -> dict:
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(None)
    _, paths = csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, True)
    return paths


def single_source_shortest_path_length(G, source, cutoff=None) -> dict:
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    csr = bg.get_csr(None)
    return csr.solve(bg.nodes, [s_idx], cutoff, None, False, False, False)


def has_path(G, source, target) -> bool:
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return True
    csr = bg.get_csr(None)
    return csr.has_path(s_idx, t_idx)


# ---- Generic shortest_path & ego_graph -------------------------------------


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


# ---- Native bpath v0.2 Algorithms (Voronoi, ALT/Bi-ALT, Turns, FIFO TD) ----


def voronoi(G, seeds, max_cost=None, weight="weight") -> tuple[dict, dict]:
    """Single-pass exact multi-source shortest-path Voronoi catchment partitioning."""
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, seeds)
    csr = bg.get_csr(weight)
    return csr.voronoi(bg.nodes, s_idxs, max_cost)


def build_landmarks(G, k: int = 16, weight: object = "weight") -> Landmarks:
    """Build farthest-point peripheral ALT / Bi-ALT landmarks for ``G``."""
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    return bg.build_landmarks(k=k, weight=weight)


def _run_alt(
    G,
    source,
    target,
    landmarks: Landmarks | None,
    k: int,
    weight: object,
    bidirectional: bool,
    return_path: bool,
):
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return (0.0, [source]) if return_path else 0.0
    lm = landmarks if landmarks is not None else bg.build_landmarks(k=k, weight=weight)
    csr = bg.get_csr(lm.weight if landmarks is not None else weight)
    res = csr.alt_p2p(bg.nodes, lm._raw, s_idx, t_idx, bidirectional, return_path)
    if res is None:
        raise nx.NetworkXNoPath(f"No path between {source!r} and {target!r}.")
    return res


def alt_path(
    G, source, target, landmarks: Landmarks | None = None, k: int = 16, weight="weight"
) -> list:
    """Goal-directed unidirectional ALT shortest path using peripheral landmarks."""
    _, path = _run_alt(G, source, target, landmarks, k, weight, False, True)
    return path


def alt_path_length(
    G, source, target, landmarks: Landmarks | None = None, k: int = 16, weight="weight"
) -> float:
    """Goal-directed unidirectional ALT shortest path distance."""
    return _run_alt(G, source, target, landmarks, k, weight, False, False)


def bidirectional_alt_path(
    G, source, target, landmarks: Landmarks | None = None, k: int = 16, weight="weight"
) -> list:
    """Symmetric Goldberg-Harrelson Bi-ALT shortest path (up to 280x faster on road grids)."""
    _, path = _run_alt(G, source, target, landmarks, k, weight, True, True)
    return path


def bidirectional_alt_path_length(
    G, source, target, landmarks: Landmarks | None = None, k: int = 16, weight="weight"
) -> float:
    """Symmetric Goldberg-Harrelson Bi-ALT shortest path distance."""
    return _run_alt(G, source, target, landmarks, k, weight, True, False)


def shortest_path_with_turns(
    G,
    source,
    target,
    turns: TurnTable,
    weight="weight",
) -> tuple[float, list]:
    """Arc-state shortest path honoring turn restrictions & penalties (supports P-loops)."""
    _check_weight(weight)
    if not isinstance(turns, TurnTable):
        raise TypeError("turns must be a bpath_nx.TurnTable instance")
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if s_idx == t_idx:
        return (0.0, [source])
    csr = bg.get_csr(weight)
    res = csr.shortest_path_with_turns(bg.nodes, turns._raw, s_idx, t_idx, True)
    if res is None:
        raise nx.NetworkXNoPath(f"No valid turn-restricted path from {source!r} to {target!r}.")
    return res


def shortest_path_time_dependent(
    G,
    source,
    target,
    edge_profiles: dict | BpathProfileSet,
    departure_time: float = 0.0,
    default_profile: TravelProfile | None = None,
    weight="weight",
) -> tuple[float, list]:
    """FIFO time-dependent earliest-arrival shortest path (100% C99, GIL released).

    Returns ``(arrival_time, path)``.
    """
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idx = _resolve_node(bg, source, "Source")
    t_idx = _resolve_node(bg, target, "Target")
    if isinstance(edge_profiles, BpathProfileSet):
        pset = edge_profiles
    else:
        pset = bg.build_profile_set(edge_profiles, default_profile=default_profile, weight=weight)
    csr = bg.get_csr(weight)
    res = csr.shortest_path_time_dependent(
        bg.nodes, pset, s_idx, t_idx, float(departure_time), True
    )
    if res is None:
        raise nx.NetworkXNoPath(f"No path from {source!r} to {target!r}.")
    return res


def solve_time_dependent(
    G,
    sources,
    edge_profiles: dict | BpathProfileSet,
    departure_time: float = 0.0,
    default_profile: TravelProfile | None = None,
    weight="weight",
) -> dict:
    """Multi-source FIFO time-dependent earliest-arrival times (100% C99, GIL released)."""
    _check_weight(weight)
    bg = _as_bpath_graph(G)
    s_idxs = _resolve_sources(bg, sources)
    if isinstance(edge_profiles, BpathProfileSet):
        pset = edge_profiles
    else:
        pset = bg.build_profile_set(edge_profiles, default_profile=default_profile, weight=weight)
    csr = bg.get_csr(weight)
    return csr.solve_time_dependent(bg.nodes, pset, s_idxs, float(departure_time))
