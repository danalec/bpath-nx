"""Zero-dependency NetworkX backend_info metadata for `bpath-nx`."""

from __future__ import annotations

DISPATCHED_FUNCTIONS = {
    "single_source_dijkstra_path_length": {
        "additional_docs": "Exact C99 bpath v0.2 sparse solver (lean Dial2 SWAR + Radix16 SIMD).",
    },
    "single_source_dijkstra_path": {
        "additional_docs": "Exact C99 bpath v0.2 sparse solver with in-C path reconstruction.",
    },
    "single_source_dijkstra": {
        "additional_docs": "Exact C99 bpath v0.2 solver (generational Dial2 u32 P2P fast path when target is given).",
    },
    "multi_source_dijkstra_path_length": {
        "additional_docs": "Exact C99 simultaneous multi-source bpath v0.2 solver.",
    },
    "multi_source_dijkstra_path": {
        "additional_docs": "Exact C99 simultaneous multi-source bpath v0.2 solver.",
    },
    "multi_source_dijkstra": {
        "additional_docs": "Exact C99 simultaneous multi-source bpath v0.2 solver.",
    },
    "dijkstra_path": {
        "additional_docs": "Sublinear point-to-point shortest path via v0.2 bpath_shortest_path_ws.",
    },
    "dijkstra_path_length": {
        "additional_docs": "Distance-only point-to-point shortest length via v0.2 bpath_shortest_path_ws.",
    },
    "bidirectional_dijkstra": {
        "additional_docs": "Exact C99 bidirectional Dijkstra via lazy O(n+m) BiCsrGraph (GIL released).",
    },
    "bidirectional_shortest_path": {
        "additional_docs": "Exact C99 unweighted bidirectional shortest path via lazy BiCsrGraph.",
    },
    "astar_path": {
        "additional_docs": "Exact C99 A* shortest path via bpath_shortest_path_astar_ws.",
    },
    "astar_path_length": {
        "additional_docs": "Exact C99 distance-only A* shortest path length.",
    },
    "shortest_path": {
        "additional_docs": "Dispatched to bpath when source is provided and method='dijkstra' (or unweighted).",
    },
    "shortest_path_length": {
        "additional_docs": "Dispatched to bpath when source is provided and method='dijkstra' (or unweighted).",
    },
    "single_source_shortest_path": {
        "additional_docs": "Exact C99 unweighted single-source shortest paths with optional cutoff.",
    },
    "single_source_shortest_path_length": {
        "additional_docs": "Exact C99 unweighted single-source shortest path lengths with optional cutoff.",
    },
    "has_path": {
        "additional_docs": "Sublinear C99 bidirectional reachability check (zero path allocation).",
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
            "Span-independent exact C99 shortest-path, bidirectional/A*/ALT, road-routing, "
            "and compact float32 backend with runtime SIMD dispatch."
        ),
        "functions": DISPATCHED_FUNCTIONS,
    }
