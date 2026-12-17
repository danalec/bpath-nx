"""`bpath-nx`: Official NetworkX 3.x backend plugin powered by C99 `bpath`."""

from bpath_nx.algorithms import (
    dijkstra_path,
    dijkstra_path_length,
    ego_graph,
    multi_source_dijkstra,
    multi_source_dijkstra_path,
    multi_source_dijkstra_path_length,
    shortest_path,
    shortest_path_length,
    single_source_dijkstra,
    single_source_dijkstra_path,
    single_source_dijkstra_path_length,
    voronoi,
)
from bpath_nx.graph import BpathGraph

__version__ = "0.1.0"


def from_networkx(G, weight: str | None = None) -> BpathGraph:
    """Explicitly wrap a NetworkX Graph/DiGraph into a cached C99 :class:`BpathGraph`."""
    return BpathGraph(G, weight_key=weight)


__all__ = [
    "__version__",
    "BpathGraph",
    "from_networkx",
    "dijkstra_path",
    "dijkstra_path_length",
    "ego_graph",
    "multi_source_dijkstra",
    "multi_source_dijkstra_path",
    "multi_source_dijkstra_path_length",
    "shortest_path",
    "shortest_path_length",
    "single_source_dijkstra",
    "single_source_dijkstra_path",
    "single_source_dijkstra_path_length",
    "voronoi",
]
