"""NetworkX backend_info entry point (kept import-light to avoid circular imports)."""

from __future__ import annotations

DISPATCHED_FUNCTIONS = {
    "single_source_dijkstra_path_length": {
        "additional_docs": "C99 bpath sparse solver (Dial2 + Radix16).",
    },
    "single_source_dijkstra_path": {
        "additional_docs": "C99 bpath sparse solver with in-C path reconstruction.",
    },
    "single_source_dijkstra": {
        "additional_docs": "C99 bpath solver (uses bpath_shortest_path_ws when target is given).",
    },
    "multi_source_dijkstra_path_length": {
        "additional_docs": "C99 simultaneous multi-source shortest-path lengths.",
    },
    "multi_source_dijkstra_path": {
        "additional_docs": "C99 simultaneous multi-source shortest paths.",
    },
    "multi_source_dijkstra": {
        "additional_docs": "C99 simultaneous multi-source shortest-path lengths and paths.",
    },
    "dijkstra_path": {
        "additional_docs": "Point-to-point shortest path via bpath_shortest_path_ws.",
    },
    "dijkstra_path_length": {
        "additional_docs": "Point-to-point shortest distance via bpath_shortest_path_ws.",
    },
    "bidirectional_dijkstra": {
        "additional_docs": "C99 bidirectional Dijkstra over lazy transposed CSR.",
    },
    "bidirectional_shortest_path": {
        "additional_docs": "C99 unweighted bidirectional shortest path.",
    },
    "astar_path": {
        "additional_docs": "Dispatched to bpath when heuristic is None.",
    },
    "astar_path_length": {
        "additional_docs": "Dispatched to bpath when heuristic is None.",
    },
    "shortest_path": {
        "additional_docs": "Dispatched to bpath when source is given and method='dijkstra' (or unweighted).",
    },
    "shortest_path_length": {
        "additional_docs": "Dispatched to bpath when source is given and method='dijkstra' (or unweighted).",
    },
    "single_source_shortest_path": {
        "additional_docs": "C99 unweighted single-source shortest paths.",
    },
    "single_source_shortest_path_length": {
        "additional_docs": "C99 unweighted single-source shortest path lengths.",
    },
    "has_path": {
        "additional_docs": "C99 bidirectional reachability check.",
    },
    "ego_graph": {
        "additional_docs": "Bounded ball extraction via bpath_query_sparse_ws.",
    },
}


def get_info() -> dict:
    return {
        "backend_name": "bpath",
        "project": "bpath-nx",
        "package": "bpath_nx",
        "url": "https://github.com/danalec/bpath-nx",
        "short_summary": "C99 shortest-path, bidirectional/ALT, road-routing, and compact float32 backend.",
        "functions": DISPATCHED_FUNCTIONS,
    }
