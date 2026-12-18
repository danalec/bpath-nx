"""`bpath-nx`: Official NetworkX 3.x backend plugin powered by C99 `bpath` v0.2."""

from bpath_nx._bpath_ext import detected_kernel, supported_kernels
from bpath_nx.algorithms import (
    alt_path,
    alt_path_length,
    astar_path,
    astar_path_length,
    bidirectional_alt_path,
    bidirectional_alt_path_length,
    bidirectional_dijkstra,
    bidirectional_shortest_path,
    build_landmarks,
    dijkstra_path,
    dijkstra_path_length,
    ego_graph,
    has_path,
    multi_source_dijkstra,
    multi_source_dijkstra_path,
    multi_source_dijkstra_path_length,
    shortest_path,
    shortest_path_length,
    shortest_path_time_dependent,
    shortest_path_with_turns,
    single_source_dijkstra,
    single_source_dijkstra_path,
    single_source_dijkstra_path_length,
    single_source_shortest_path,
    single_source_shortest_path_length,
    solve_time_dependent,
    voronoi,
)
from bpath_nx.graph import (
    BpathCompactGraph,
    BpathGraph,
    Landmarks,
    TravelProfile,
    TurnTable,
)

__version__ = "0.2.0"


def from_networkx(G, weight: str | None = None) -> BpathGraph:
    """Explicitly wrap a NetworkX Graph/DiGraph into a cached C99 :class:`BpathGraph`."""
    return BpathGraph(G, weight_key=weight)


def from_networkx_compact(G, weight: str | None = "weight") -> BpathCompactGraph:
    """Wrap a NetworkX Graph/DiGraph into a 50%-RAM 8 B/arc ``float32`` :class:`BpathCompactGraph`."""
    return BpathCompactGraph(G, weight=weight)


__all__ = [
    "__version__",
    "BpathGraph",
    "BpathCompactGraph",
    "Landmarks",
    "TurnTable",
    "TravelProfile",
    "from_networkx",
    "from_networkx_compact",
    "detected_kernel",
    "supported_kernels",
    "alt_path",
    "alt_path_length",
    "astar_path",
    "astar_path_length",
    "bidirectional_alt_path",
    "bidirectional_alt_path_length",
    "bidirectional_dijkstra",
    "bidirectional_shortest_path",
    "build_landmarks",
    "dijkstra_path",
    "dijkstra_path_length",
    "ego_graph",
    "has_path",
    "multi_source_dijkstra",
    "multi_source_dijkstra_path",
    "multi_source_dijkstra_path_length",
    "shortest_path",
    "shortest_path_length",
    "shortest_path_time_dependent",
    "shortest_path_with_turns",
    "single_source_dijkstra",
    "single_source_dijkstra_path",
    "single_source_dijkstra_path_length",
    "single_source_shortest_path",
    "single_source_shortest_path_length",
    "solve_time_dependent",
    "voronoi",
]
