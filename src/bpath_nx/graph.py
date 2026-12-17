"""NetworkX backend graph wrapper backed by C99 bpath CSR + persistent workspace."""

from __future__ import annotations

import threading
import networkx as nx
from bpath_nx._bpath_ext import BpathCsr


class BpathGraph:
    """Backend graph object cached by NetworkX 3.x under ``G.__networkx_cache__``.

    Lazily compiles a contiguous C99 CSR + reusable ``bpath_workspace`` per edge
    weight attribute so repeated shortest-path, isochrone, and ego-graph queries
    run in C99 with zero re-conversion and zero per-query allocations.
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
        # Lazily populated cache: weight_key (str | None) -> BpathCsr
        self._csr_by_weight: dict[object, BpathCsr] = {}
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

    def to_networkx(self) -> nx.Graph:
        return self._nx_graph
