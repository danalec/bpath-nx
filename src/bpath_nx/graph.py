"""NetworkX backend graph wrappers and v0.2 routing structures (Landmarks, TurnTable, TravelProfile, Compact)."""

from __future__ import annotations

import threading
import networkx as nx
from bpath_nx._bpath_ext import (
    BpathCompactCsr,
    BpathCsr,
    BpathLandmarks,
    BpathProfile,
    BpathProfileSet,
    BpathTurnTable,
)


class Landmarks:
    """Precomputed peripheral ALT / Bi-ALT landmark table bound to a :class:`BpathGraph`."""

    def __init__(self, bg: BpathGraph, weight: object, raw: BpathLandmarks):
        self._bg = bg
        self._weight = weight
        self._raw = raw

    @property
    def k(self) -> int:
        return self._raw.num_landmarks()

    @property
    def weight(self) -> object:
        return self._weight

    def selected_nodes(self) -> list:
        return [self._bg.nodes[i] for i in self._raw.selected_indices()]

    def heuristic_forward(self, u, goal) -> float:
        u_idx = self._bg.node_to_idx.get(u)
        g_idx = self._bg.node_to_idx.get(goal)
        if u_idx is None:
            raise nx.NodeNotFound(f"Node {u!r} not in graph")
        if g_idx is None:
            raise nx.NodeNotFound(f"Node {goal!r} not in graph")
        return self._raw.heuristic_forward(u_idx, g_idx)

    def heuristic_backward(self, start, u) -> float:
        s_idx = self._bg.node_to_idx.get(start)
        u_idx = self._bg.node_to_idx.get(u)
        if s_idx is None:
            raise nx.NodeNotFound(f"Node {start!r} not in graph")
        if u_idx is None:
            raise nx.NodeNotFound(f"Node {u!r} not in graph")
        return self._raw.heuristic_backward(s_idx, u_idx)


class TurnTable:
    """Compact turn restriction and penalty table with 4096-bit L1 ``(u, v)`` filter."""

    def __init__(
        self,
        G,
        forbidden=(),
        penalties=(),
        u_turn_penalty: float | None = 0.0,
    ):
        bg = G if isinstance(G, BpathGraph) else BpathGraph(G)
        self._bg = bg
        rules: list[tuple[int, int, int, float | None]] = []

        for triple in forbidden:
            u, v, w = triple
            ui = bg.node_to_idx.get(u)
            vi = bg.node_to_idx.get(v)
            wi = bg.node_to_idx.get(w)
            if ui is None or vi is None or wi is None:
                raise nx.NodeNotFound(f"Turn triple {(u, v, w)!r} contains node not in graph")
            rules.append((ui, vi, wi, None))

        for entry in penalties:
            u, v, w, cost = entry
            ui = bg.node_to_idx.get(u)
            vi = bg.node_to_idx.get(v)
            wi = bg.node_to_idx.get(w)
            if ui is None or vi is None or wi is None:
                raise nx.NodeNotFound(f"Turn penalty {(u, v, w)!r} contains node not in graph")
            rules.append((ui, vi, wi, float(cost) if cost is not None else None))

        uturn = float("inf") if u_turn_penalty is None else float(u_turn_penalty)
        self._raw = BpathTurnTable.from_rules(rules, uturn)

    def __len__(self) -> int:
        return self._raw.num_rules()

    def penalty(self, u, v, w) -> float:
        ui = self._bg.node_to_idx.get(u)
        vi = self._bg.node_to_idx.get(v)
        wi = self._bg.node_to_idx.get(w)
        if ui is None or vi is None or wi is None:
            raise nx.NodeNotFound(f"Turn triple {(u, v, w)!r} contains node not in graph")
        return self._raw.penalty(ui, vi, wi)


class TravelProfile:
    """FIFO-validated piecewise-linear (optionally periodic) edge travel-time profile."""

    def __init__(self, points, period: float = 0.0):
        pts = [(float(t), float(w)) for t, w in points]
        self._raw = BpathProfile.create(pts, float(period))

    @property
    def period(self) -> float:
        return self._raw.period()

    def __len__(self) -> int:
        return self._raw.num_points()

    def eval(self, depart_t: float) -> float:
        return self._raw.eval(float(depart_t))


class BpathGraph:
    """Backend graph object cached by NetworkX 3.x under ``G.__networkx_cache__``.

    Lazily compiles a contiguous C99 CSR + reusable ``bpath_workspace`` per edge
    weight attribute so repeated shortest-path, bidirectional, ALT, road-routing,
    and ego-graph queries run in C99 with zero re-conversion.
    """

    __networkx_backend__ = "bpath"

    def __init__(self, nx_graph: nx.Graph, weight_key: str | None = None):
        if nx_graph.is_multigraph():
            raise TypeError("bpath backend does not support MultiGraph / MultiDiGraph")
        if callable(weight_key):
            raise NotImplementedError(
                "bpath backend does not support callable weight functions"
            )
        self._nx_graph = nx_graph
        self._directed = nx_graph.is_directed()
        self.nodes: list = list(nx_graph.nodes())
        self.node_to_idx: dict = {node: idx for idx, node in enumerate(self.nodes)}
        self._csr_by_weight: dict[object, BpathCsr] = {}
        self._landmarks_cache: dict[tuple[object, int], Landmarks] = {}
        self._csr_lock = threading.Lock()
        if weight_key is not None:
            self.get_csr(weight_key)

    def is_directed(self) -> bool:
        return self._directed

    def is_multigraph(self) -> bool:
        return False

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, node) -> bool:
        try:
            return node in self.node_to_idx
        except TypeError:
            return False

    def get_csr(self, weight: object = None) -> BpathCsr:
        if callable(weight):
            raise NotImplementedError(
                "bpath backend does not support callable weight functions"
            )
        csr = self._csr_by_weight.get(weight)
        if csr is not None:
            return csr
        with self._csr_lock:
            csr = self._csr_by_weight.get(weight)
            if csr is None:
                csr = BpathCsr.from_nx_adj(
                    self._nx_graph._adj,
                    self.nodes,
                    self.node_to_idx,
                    weight,
                    1.0,
                )
                self._csr_by_weight[weight] = csr
            return csr

    def build_landmarks(self, k: int = 16, weight: object = "weight") -> Landmarks:
        """Build (or return cached) farthest-point peripheral ALT/Bi-ALT landmarks."""
        key = (weight, int(k))
        lm = self._landmarks_cache.get(key)
        if lm is not None:
            return lm
        csr = self.get_csr(weight)
        raw = csr.build_landmarks(int(k))
        with self._csr_lock:
            lm = self._landmarks_cache.get(key)
            if lm is None:
                lm = Landmarks(self, weight, raw)
                self._landmarks_cache[key] = lm
            return lm

    def build_profile_set(
        self,
        edge_profiles: dict,
        default_profile: TravelProfile | None = None,
        weight: object = "weight",
    ) -> BpathProfileSet:
        """Bind per-edge :class:`TravelProfile` instances to CSR arcs for GIL-free FIFO routing."""
        csr = self.get_csr(weight)
        idx_map: dict[tuple[int, int], BpathProfile] = {}
        for (u, v), prof in edge_profiles.items():
            if not isinstance(prof, TravelProfile):
                raise TypeError("edge_profiles values must be TravelProfile instances")
            ui = self.node_to_idx.get(u)
            vi = self.node_to_idx.get(v)
            if ui is None or vi is None:
                raise nx.NodeNotFound(f"Edge {(u, v)!r} contains node not in graph")
            idx_map[(ui, vi)] = prof._raw
            if not self._directed:
                idx_map[(vi, ui)] = prof._raw
        def_raw = default_profile._raw if default_profile is not None else None
        return BpathProfileSet.build(csr, idx_map, def_raw)

    def to_compact(self, weight: object = "weight") -> BpathCompactGraph:
        """Convert this graph to a 50%-RAM 8 B/arc ``float32`` :class:`BpathCompactGraph`."""
        csr = self.get_csr(weight)
        compact = BpathCompactCsr.from_csr(csr)
        return BpathCompactGraph._from_raw(self.nodes, self.node_to_idx, self._directed, compact)

    def memory_bytes(self, weight: object = "weight") -> int:
        return self.get_csr(weight).memory_bytes()

    def to_networkx(self) -> nx.Graph:
        return self._nx_graph


class BpathCompactGraph:
    """Continental-scale 8 B/arc 32-bit ``float`` compact graph (~47% less CSR RAM)."""

    def __init__(self, nx_graph: nx.Graph, weight: object = "weight"):
        if nx_graph.is_multigraph():
            raise TypeError("bpath compact mode does not support MultiGraph / MultiDiGraph")
        if callable(weight):
            raise NotImplementedError(
                "bpath backend does not support callable weight functions"
            )
        self._directed = nx_graph.is_directed()
        self.nodes: list = list(nx_graph.nodes())
        self.node_to_idx: dict = {node: idx for idx, node in enumerate(self.nodes)}
        self._csr = BpathCompactCsr.from_nx_adj(
            nx_graph._adj, self.nodes, self.node_to_idx, weight, 1.0
        )

    @classmethod
    def _from_raw(
        cls,
        nodes: list,
        node_to_idx: dict,
        directed: bool,
        raw: BpathCompactCsr,
    ) -> BpathCompactGraph:
        obj = cls.__new__(cls)
        obj._directed = directed
        obj.nodes = nodes
        obj.node_to_idx = node_to_idx
        obj._csr = raw
        return obj

    def is_directed(self) -> bool:
        return self._directed

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, node) -> bool:
        try:
            return node in self.node_to_idx
        except TypeError:
            return False

    def memory_bytes(self) -> int:
        return self._csr.memory_bytes()

    def num_nodes(self) -> int:
        return self._csr.num_nodes()

    def num_arcs(self) -> int:
        return self._csr.num_arcs()

    def _resolve_node(self, node, label: str = "Node") -> int:
        try:
            idx = self.node_to_idx.get(node)
        except TypeError:
            idx = None
        if idx is None:
            raise nx.NodeNotFound(f"{label} {node!r} not in graph")
        return idx

    def _resolve_sources(self, sources) -> list[int]:
        src_list = list(sources)
        if not src_list:
            raise ValueError("sources must not be empty")
        seen: set[int] = set()
        out: list[int] = []
        for s in src_list:
            idx = self._resolve_node(s, "Source")
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
        return out

    def shortest_path(self, source, target) -> list:
        _, path = self.shortest_path_with_length(source, target)
        return path

    def shortest_path_length(self, source, target) -> float:
        s_idx = self._resolve_node(source, "Source")
        t_idx = self._resolve_node(target, "Target")
        res = self._csr.shortest_path_p2p(self.nodes, s_idx, t_idx, False)
        if res is None:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        return res

    def shortest_path_with_length(self, source, target) -> tuple[float, list]:
        s_idx = self._resolve_node(source, "Source")
        t_idx = self._resolve_node(target, "Target")
        res = self._csr.shortest_path_p2p(self.nodes, s_idx, t_idx, True)
        if res is None:
            raise nx.NetworkXNoPath(f"No path to {target!r}.")
        return res

    def sssp(self, source) -> dict:
        s_idx = self._resolve_node(source, "Source")
        return self._csr.sssp(self.nodes, s_idx)

    def driving_distance(self, seeds, budget: float | None = None) -> dict:
        s_idxs = self._resolve_sources(seeds)
        return self._csr.driving_distance(self.nodes, s_idxs, budget)

    def voronoi(self, seeds, max_cost: float | None = None) -> tuple[dict, dict]:
        s_idxs = self._resolve_sources(seeds)
        return self._csr.voronoi(self.nodes, s_idxs, max_cost)
