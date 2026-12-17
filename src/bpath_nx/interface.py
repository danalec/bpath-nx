"""Official NetworkX 3.x backend interface for `bpath-nx` (backend name: `"bpath"`)."""

from __future__ import annotations

import networkx as nx
from bpath_nx import algorithms
from bpath_nx._info import DISPATCHED_FUNCTIONS, get_info
from bpath_nx.graph import BpathGraph

# Positional index of the weight/distance argument in each NetworkX function's
# signature (NetworkX's @argmap binds arguments positionally into `args` before
# calling `can_run`).
_WEIGHT_ARG_SPEC: dict[str, tuple[int, str, object]] = {
    "single_source_dijkstra_path_length": (3, "weight", "weight"),
    "single_source_dijkstra_path": (3, "weight", "weight"),
    "single_source_dijkstra": (4, "weight", "weight"),
    "multi_source_dijkstra_path_length": (3, "weight", "weight"),
    "multi_source_dijkstra_path": (3, "weight", "weight"),
    "multi_source_dijkstra": (4, "weight", "weight"),
    "dijkstra_path": (3, "weight", "weight"),
    "dijkstra_path_length": (3, "weight", "weight"),
    "shortest_path": (3, "weight", None),
    "shortest_path_length": (3, "weight", None),
    "ego_graph": (5, "distance", None),
}


def _get_arg(args: tuple, kwargs: dict, pos: int, key: str, default=None):
    if pos < len(args):
        return args[pos]
    return kwargs.get(key, default)


__all__ = ["BackendInterface", "DISPATCHED_FUNCTIONS", "get_info"]


class BackendInterface:
    """Entry point for ``networkx.backends``."""

    single_source_dijkstra_path_length = staticmethod(
        algorithms.single_source_dijkstra_path_length
    )
    single_source_dijkstra_path = staticmethod(algorithms.single_source_dijkstra_path)
    single_source_dijkstra = staticmethod(algorithms.single_source_dijkstra)
    multi_source_dijkstra_path_length = staticmethod(
        algorithms.multi_source_dijkstra_path_length
    )
    multi_source_dijkstra_path = staticmethod(algorithms.multi_source_dijkstra_path)
    multi_source_dijkstra = staticmethod(algorithms.multi_source_dijkstra)
    dijkstra_path = staticmethod(algorithms.dijkstra_path)
    dijkstra_path_length = staticmethod(algorithms.dijkstra_path_length)
    shortest_path = staticmethod(algorithms.shortest_path)
    shortest_path_length = staticmethod(algorithms.shortest_path_length)
    ego_graph = staticmethod(algorithms.ego_graph)

    @staticmethod
    def convert_from_nx(
        G,
        edge_attrs=None,
        node_attrs=None,
        preserve_edge_attrs=False,
        preserve_node_attrs=False,
        preserve_graph_attrs=False,
        name=None,
        graph_name=None,
    ) -> BpathGraph:
        if isinstance(G, BpathGraph):
            return G
        return BpathGraph(G)

    @staticmethod
    def convert_to_nx(result, *, name=None):
        if isinstance(result, BpathGraph):
            return result.to_networkx()
        return result

    @staticmethod
    def can_run(name: str, args: tuple, kwargs: dict) -> bool:
        if name not in DISPATCHED_FUNCTIONS:
            return False

        G = _get_arg(args, kwargs, 0, "G", None)
        if G is None:
            return False
        if isinstance(G, nx.Graph) and G.is_multigraph():
            return False

        pos, key, default = _WEIGHT_ARG_SPEC[name]
        weight = _get_arg(args, kwargs, pos, key, default)
        if callable(weight):
            return False

        if name in ("shortest_path", "shortest_path_length"):
            source = _get_arg(args, kwargs, 1, "source", None)
            if source is None:
                return False
            method = _get_arg(args, kwargs, 4, "method", "dijkstra")
            if method == "dijkstra":
                return True
            # NetworkX ignores method when weight is None (unweighted BFS),
            # but still validates method is in ("dijkstra", "bellman-ford").
            if weight is None and method == "bellman-ford":
                return True
            return False

        return True
