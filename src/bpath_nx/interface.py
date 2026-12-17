"""Official NetworkX 3.x backend interface for `bpath-nx` (backend name: `"bpath"`)."""

from __future__ import annotations

import networkx as nx
from bpath_nx import algorithms
from bpath_nx.graph import BpathGraph

DISPATCHED_FUNCTIONS = {
    "single_source_dijkstra_path_length": {
        "additional_docs": "Exact C99 bpath sparse solver (Dial2 + IEEE-754 Radix Heap).",
    },
    "single_source_dijkstra_path": {
        "additional_docs": "Exact C99 bpath sparse solver with in-C path reconstruction.",
    },
    "single_source_dijkstra": {
        "additional_docs": "Exact C99 bpath solver (uses BPATH_STOP_ANY_TARGET when target is given).",
    },
    "multi_source_dijkstra_path_length": {
        "additional_docs": "Exact C99 simultaneous multi-source bpath solver.",
    },
    "multi_source_dijkstra_path": {
        "additional_docs": "Exact C99 simultaneous multi-source bpath solver.",
    },
    "multi_source_dijkstra": {
        "additional_docs": "Exact C99 simultaneous multi-source bpath solver.",
    },
    "dijkstra_path": {
        "additional_docs": "Point-to-point shortest path via BPATH_STOP_ANY_TARGET.",
    },
    "dijkstra_path_length": {
        "additional_docs": "Point-to-point shortest distance via BPATH_STOP_ANY_TARGET.",
    },
    "shortest_path": {
        "additional_docs": "Dispatched to bpath when source is provided and method='dijkstra'.",
    },
    "shortest_path_length": {
        "additional_docs": "Dispatched to bpath when source is provided and method='dijkstra'.",
    },
    "ego_graph": {
        "additional_docs": "Sublinear O(|V_r| + |E_r|) bounded ball extraction via bpath_query_sparse_ws.",
    },
}


def get_info() -> dict:
    """Entry point for ``networkx.backend_info``."""
    return {
        "backend_name": "bpath",
        "project": "bpath-nx",
        "package": "bpath_nx",
        "url": "https://github.com/danalec/bpath-nx",
        "short_summary": (
            "Span-independent exact C99 shortest-path & sublinear isochrone backend "
            "(2-level bitmap Dial ring + IEEE-754 Base-16/Base-2 Radix Heap)."
        ),
        "functions": DISPATCHED_FUNCTIONS,
    }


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
        if not args:
            return False
        G = args[0]
        if isinstance(G, nx.Graph) and G.is_multigraph():
            return False

        # Reject callable weight functions (not supported by static CSR)
        weight = kwargs.get("weight", None)
        if callable(weight):
            return False
        distance = kwargs.get("distance", None)
        if callable(distance):
            return False

        if name in ("shortest_path", "shortest_path_length"):
            method = kwargs.get("method", "dijkstra")
            if method != "dijkstra":
                return False
            # Only dispatch when a source is provided (all-pairs falls back cleanly)
            has_source = (len(args) >= 2 and args[1] is not None) or (
                kwargs.get("source") is not None
            )
            if not has_source:
                return False

        return True
