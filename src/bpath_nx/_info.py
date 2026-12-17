"""Zero-dependency NetworkX backend_info metadata for `bpath-nx`."""

from __future__ import annotations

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
        "additional_docs": "Dispatched to bpath when source is provided and method='dijkstra' (or unweighted).",
    },
    "shortest_path_length": {
        "additional_docs": "Dispatched to bpath when source is provided and method='dijkstra' (or unweighted).",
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
