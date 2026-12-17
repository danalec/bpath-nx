from concurrent.futures import ThreadPoolExecutor
import math
import random
import subprocess
import sys
import networkx as nx
import pytest
import bpath_nx
from bpath_nx.interface import BackendInterface


@pytest.fixture(autouse=True)
def _silence_nx_cache_warning():
    nx.config.warnings_to_ignore.add("cache")
    yield


def _make_random_digraph(n=250, m=1000, seed=42, max_w=50.0, use_str_nodes=False):
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [f"node_{i}" if use_str_nodes else i for i in range(n)]
    G.add_nodes_from(nodes)
    for _ in range(m):
        u = nodes[rng.randrange(n)]
        v = nodes[rng.randrange(n)]
        if u != v:
            w = round(rng.random() * max_w, 3)
            G.add_edge(u, v, weight=w, cost=w * 2.0 + 1.0)
    return G, nodes


def test_networkx_backend_autodiscovery():
    assert "bpath" in nx.config.backends
    info = nx.utils.backends.backend_info["bpath"]
    assert info["project"] == "bpath-nx"
    assert "single_source_dijkstra" in info["functions"]
    assert "ego_graph" in info["functions"]


def test_import_bpath_nx_before_networkx_no_circular_import():
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-c",
            "import bpath_nx, networkx as nx; assert 'bpath' in nx.config.backends",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("use_str", [False, True])
def test_single_and_multi_source_dijkstra_equivalence(directed, use_str):
    G, nodes = _make_random_digraph(220, 900, seed=101, use_str_nodes=use_str)
    if not directed:
        G = G.to_undirected()

    src = nodes[0]
    tgt = nodes[150]
    srcs = [nodes[0], nodes[50], nodes[120]]

    # 1. single_source_dijkstra_path_length (unbounded, bounded, zero, negative cutoff)
    for cutoff in [None, 35.0, 0.0, -1.0]:
        ref = nx.single_source_dijkstra_path_length(
            G, src, cutoff=cutoff, backend="networkx"
        )
        got = nx.single_source_dijkstra_path_length(
            G, src, cutoff=cutoff, backend="bpath"
        )
        assert set(ref.keys()) == set(got.keys())
        for k in ref:
            assert math.isclose(ref[k], got[k], rel_tol=1e-12, abs_tol=1e-12)

    # 2. single_source_dijkstra (lengths + paths)
    ref_d, _ = nx.single_source_dijkstra(G, src, cutoff=40.0, backend="networkx")
    got_d, got_p = nx.single_source_dijkstra(G, src, cutoff=40.0, backend="bpath")
    assert set(ref_d.keys()) == set(got_d.keys()) == set(got_p.keys())
    for k, path in got_p.items():
        assert path[0] == src and path[-1] == k
        total = sum(G[u][v]["weight"] for u, v in zip(path[:-1], path[1:]))
        assert math.isclose(total, ref_d[k], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(got_d[k], ref_d[k], rel_tol=1e-12, abs_tol=1e-12)

    # 3. Point-to-point dijkstra_path & dijkstra_path_length & shortest_path
    ref_len = nx.dijkstra_path_length(G, src, tgt, backend="networkx")
    got_len = nx.dijkstra_path_length(G, src, tgt, backend="bpath")
    assert math.isclose(ref_len, got_len, rel_tol=1e-12, abs_tol=1e-12)

    got_path = nx.dijkstra_path(G, src, tgt, backend="bpath")
    assert got_path[0] == src and got_path[-1] == tgt
    assert math.isclose(
        sum(G[u][v]["weight"] for u, v in zip(got_path[:-1], got_path[1:])),
        ref_len,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    got_sp = nx.shortest_path(G, src, tgt, weight="cost", backend="bpath")
    ref_sp_len = nx.shortest_path_length(G, src, tgt, weight="cost", backend="networkx")
    got_sp_len = nx.shortest_path_length(G, src, tgt, weight="cost", backend="bpath")
    assert math.isclose(ref_sp_len, got_sp_len, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        sum(G[u][v]["cost"] for u, v in zip(got_sp[:-1], got_sp[1:])),
        ref_sp_len,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # 4. multi_source_dijkstra_path_length & multi_source_dijkstra (with & without cutoff)
    for cutoff in [None, 30.0, -5.0]:
        ref_m = nx.multi_source_dijkstra_path_length(
            G, srcs, cutoff=cutoff, backend="networkx"
        )
        got_m = nx.multi_source_dijkstra_path_length(
            G, srcs, cutoff=cutoff, backend="bpath"
        )
        assert set(ref_m.keys()) == set(got_m.keys())
        for k in ref_m:
            assert math.isclose(ref_m[k], got_m[k], rel_tol=1e-12, abs_tol=1e-12)

    ref_md, _ = nx.multi_source_dijkstra(G, srcs, target=tgt, backend="networkx")
    got_md, got_mp = nx.multi_source_dijkstra(G, srcs, target=tgt, backend="bpath")
    assert math.isclose(ref_md, got_md, rel_tol=1e-12, abs_tol=1e-12)
    assert got_mp[0] in srcs and got_mp[-1] == tgt

    # Multi-source with cutoff & target
    ref_mc, _ = nx.multi_source_dijkstra(
        G, srcs, target=tgt, cutoff=ref_md + 1.0, backend="networkx"
    )
    got_mc, got_mcp = nx.multi_source_dijkstra(
        G, srcs, target=tgt, cutoff=ref_md + 1.0, backend="bpath"
    )
    assert math.isclose(ref_mc, got_mc, rel_tol=1e-12, abs_tol=1e-12)
    assert got_mcp[0] in srcs and got_mcp[-1] == tgt


def test_hidden_none_weight_edges():
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=2.0)
    G.add_edge(1, 2, weight=None)  # hidden edge per NetworkX semantics
    G.add_edge(0, 2, weight=10.0)
    G.add_edge(2, 3, weight=5.0)
    G.add_edge(3, 4)  # missing key -> default weight 1.0

    ref = nx.single_source_dijkstra_path_length(G, 0, backend="networkx")
    got = nx.single_source_dijkstra_path_length(G, 0, backend="bpath")
    assert ref == got
    assert got[2] == 10.0
    assert got[4] == 16.0

    # Unweighted query (weight=None) still traverses edge (1, 2) with weight 1.0
    ref_u = nx.shortest_path_length(G, 0, 2, weight=None, backend="networkx")
    got_u = nx.shortest_path_length(G, 0, 2, weight=None, backend="bpath")
    assert got_u == ref_u == 1.0


def test_graph_views_support():
    G, nodes = _make_random_digraph(80, 320, seed=55)
    sub = G.subgraph(nodes[:50])
    rev = G.reverse(copy=False)
    undir_view = G.to_undirected(as_view=True)
    restricted = nx.restricted_view(G, [nodes[1]], [(nodes[0], nodes[2])])

    for view in (sub, rev, undir_view, restricted):
        s = nodes[0]
        ref = nx.single_source_dijkstra_path_length(view, s, backend="networkx")
        got = nx.single_source_dijkstra_path_length(view, s, backend="bpath")
        assert set(ref.keys()) == set(got.keys())
        for k in ref:
            assert math.isclose(ref[k], got[k], rel_tol=1e-12, abs_tol=1e-12)


def test_ego_graph_weighted_unweighted_undirected_and_negative_radius():
    G, nodes = _make_random_digraph(180, 650, seed=77)
    # Add asymmetric reciprocal edge to verify undirected=True matches NetworkX
    G.add_edge(nodes[10], nodes[11], weight=1.0)
    G.add_edge(nodes[11], nodes[10], weight=20.0)
    center = nodes[10]

    for dist_key, radius in [(None, 2), ("weight", 25.0), (None, -1), ("weight", -1.0)]:
        for center_flag in [True, False]:
            for undir_flag in [False, True]:
                ref = nx.ego_graph(
                    G,
                    center,
                    radius=radius,
                    center=center_flag,
                    undirected=undir_flag,
                    distance=dist_key,
                    backend="networkx",
                )
                got = nx.ego_graph(
                    G,
                    center,
                    radius=radius,
                    center=center_flag,
                    undirected=undir_flag,
                    distance=dist_key,
                    backend="bpath",
                )
                assert set(ref.nodes()) == set(got.nodes())
                assert set(ref.edges()) == set(got.edges())


def test_voronoi_exactness():
    G = nx.grid_2d_graph(25, 25)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    seeds = [(0, 0), (0, 24), (24, 0), (24, 24)]
    nearest, dists = bpath_nx.voronoi(G, seeds)
    assert len(nearest) == 625
    for (x, y), d in dists.items():
        d_min = min(abs(x - sx) + abs(y - sy) for sx, sy in seeds)
        sx, sy = nearest[(x, y)]
        assert d == float(d_min)
        assert abs(x - sx) + abs(y - sy) == d_min

    # Bounded Voronoi & invalid max_cost
    n_b, d_b = bpath_nx.voronoi(G, seeds, max_cost=3.0)
    assert all(dist <= 3.0 for dist in d_b.values())
    assert set(n_b.keys()) == set(d_b.keys())
    with pytest.raises(ValueError):
        bpath_nx.voronoi(G, seeds, max_cost=-1.0)


def test_zero_weights_self_loops_and_degenerate_graphs():
    G = nx.DiGraph()
    G.add_edge(0, 0, weight=0.0)
    G.add_edge(0, 1, weight=0.0)
    G.add_edge(1, 2, weight=0.0)
    G.add_edge(2, 3, weight=2.5)
    G.add_edge(0, 3, weight=10.0)

    ref_d, ref_p = nx.single_source_dijkstra(G, 0, backend="networkx")
    got_d, got_p = nx.single_source_dijkstra(G, 0, backend="bpath")
    assert ref_d == got_d
    assert got_p[3] == [0, 1, 2, 3]
    assert nx.dijkstra_path(G, 0, 3, backend="bpath") == [0, 1, 2, 3]

    # Single-node and empty graphs
    G_one = nx.Graph()
    G_one.add_node("solo")
    assert nx.single_source_dijkstra_path_length(G_one, "solo", backend="bpath") == {
        "solo": 0.0
    }
    assert nx.dijkstra_path(G_one, "solo", "solo", backend="bpath") == ["solo"]

    G_empty = nx.Graph()
    with pytest.raises(nx.NodeNotFound):
        nx.single_source_dijkstra_path_length(G_empty, 0, backend="bpath")


def test_exception_parity_and_can_run_bound_args():
    G = nx.DiGraph()
    G.add_edge("A", "B", weight=10.0)
    G.add_edge("B", "C", weight=10.0)
    G.add_node("ISOLATED")

    # Cache invalidation on NetworkX graph mutation
    assert nx.dijkstra_path_length(G, "A", "C", backend="bpath") == 20.0
    G.add_edge("A", "C", weight=3.0)
    assert nx.dijkstra_path_length(G, "A", "C", backend="bpath") == 3.0

    # Missing target exception parity: NetworkXNoPath for dijkstra_*, NodeNotFound for shortest_path
    with pytest.raises(nx.NetworkXNoPath):
        nx.dijkstra_path(G, "A", "ISOLATED", backend="bpath")
    with pytest.raises(nx.NetworkXNoPath):
        nx.dijkstra_path(G, "A", "MISSING_TARGET", backend="bpath")
    with pytest.raises(nx.NetworkXNoPath):
        nx.dijkstra_path_length(G, "A", "MISSING_TARGET", backend="bpath")
    with pytest.raises(nx.NetworkXNoPath):
        nx.single_source_dijkstra(G, "A", target="MISSING_TARGET", backend="bpath")
    with pytest.raises(nx.NetworkXNoPath):
        nx.multi_source_dijkstra(G, ["A"], target="MISSING_TARGET", backend="bpath")
    with pytest.raises(nx.NodeNotFound):
        nx.shortest_path(G, "A", "MISSING_TARGET", weight="weight", backend="bpath")
    with pytest.raises(nx.NodeNotFound):
        nx.shortest_path_length(G, "A", "MISSING_TARGET", weight=None, backend="bpath")
    with pytest.raises(nx.NodeNotFound):
        nx.dijkstra_path(G, "MISSING", "C", backend="bpath")
    with pytest.raises(nx.NodeNotFound):
        nx.dijkstra_path(G, ["unhashable"], "C", backend="bpath")
    with pytest.raises(ValueError):
        nx.multi_source_dijkstra_path_length(G, [], backend="bpath")

    # source == target even with negative cutoff matches NetworkX
    assert nx.single_source_dijkstra(G, "A", target="A", cutoff=-5, backend="bpath") == (
        0.0,
        ["A"],
    )
    assert nx.multi_source_dijkstra(
        G, ["A", "B"], target="A", cutoff=-5, backend="bpath"
    ) == (0.0, ["A"])

    # Callable weights (positional AND keyword) rejected by can_run & explicit backend
    wfn = lambda u, v, d: 42.0  # noqa: E731
    assert BackendInterface.can_run("dijkstra_path", (G, "A", "C", wfn), {}) is False
    assert (
        BackendInterface.can_run("single_source_dijkstra", (G, "A", "C", None, wfn), {})
        is False
    )
    assert (
        BackendInterface.can_run("ego_graph", (G, "A", 1, True, False, wfn), {}) is False
    )
    with pytest.raises(NotImplementedError):
        nx.dijkstra_path_length(G, "A", "C", weight=wfn, backend="bpath")
    with pytest.raises(NotImplementedError):
        nx.ego_graph(G, "A", radius=1, distance=wfn, backend="bpath")

    # shortest_path method validation (positional & keyword)
    assert (
        BackendInterface.can_run(
            "shortest_path", (G, "A", "C", "weight", "bellman-ford"), {}
        )
        is False
    )
    assert (
        BackendInterface.can_run("shortest_path", (G, "A", "C", None, "bellman-ford"), {})
        is True
    )
    assert nx.shortest_path(
        G, "A", "C", weight=None, method="bellman-ford", backend="bpath"
    ) == ["A", "C"]
    with pytest.raises(NotImplementedError):
        nx.shortest_path(
            G, "A", "C", weight="weight", method="bellman-ford", backend="bpath"
        )
    with pytest.raises(NotImplementedError):
        nx.shortest_path(G, "A", "C", weight="weight", method="bogus", backend="bpath")
    with pytest.raises(ValueError):
        bpath_nx.shortest_path(G, "A", "C", weight="weight", method="bogus")

    # Automatic fallback handles callable weights, bellman-ford, & invalid methods cleanly
    prev_prio = list(nx.config.backend_priority.algos)
    prev_fb = nx.config.fallback_to_nx
    try:
        nx.config.backend_priority = ["bpath"]
        nx.config.fallback_to_nx = True
        assert nx.dijkstra_path_length(G, "A", "C", weight=wfn) == 42.0
        with pytest.raises(ValueError):
            nx.shortest_path(G, "A", "C", weight="weight", method="bogus")
    finally:
        nx.config.backend_priority = prev_prio
        nx.config.fallback_to_nx = prev_fb

    # Negative, NaN, and Inf weights rejected cleanly
    for bad_w in (-2.0, float("nan"), float("inf")):
        G_bad = nx.DiGraph()
        G_bad.add_edge(0, 1, weight=bad_w)
        with pytest.raises(ValueError):
            nx.dijkstra_path_length(G_bad, 0, 1, backend="bpath")

    # MultiGraph rejected cleanly
    MG = nx.MultiGraph()
    MG.add_edge(0, 1, weight=1.0)
    assert BackendInterface.can_run("dijkstra_path", (MG, 0, 1), {}) is False
    with pytest.raises(TypeError):
        bpath_nx.from_networkx(MG)


def test_multithreaded_concurrent_queries_and_c_bounds_safety():
    G, nodes = _make_random_digraph(400, 2400, seed=999)
    bg = bpath_nx.from_networkx(G, weight="weight")
    pairs = [(nodes[i % 40], nodes[(i * 7 + 13) % 400]) for i in range(64)]

    # Single-threaded reference lengths
    ref_lens = {}
    for s, t in pairs:
        try:
            ref_lens[(s, t)] = nx.dijkstra_path_length(G, s, t, backend="networkx")
        except nx.NetworkXNoPath:
            ref_lens[(s, t)] = None

    def worker(pair):
        s, t = pair
        try:
            got_len = bpath_nx.dijkstra_path_length(bg, s, t)
        except nx.NetworkXNoPath:
            got_len = None
        d_map = bpath_nx.single_source_dijkstra_path_length(bg, s, cutoff=25.0)
        assert s in d_map and d_map[s] == 0.0
        return pair, got_len

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, pairs * 3))

    for pair, got_len in results:
        expected = ref_lens[pair]
        if expected is None:
            assert got_len is None
        else:
            assert got_len is not None
            assert math.isclose(got_len, expected, rel_tol=1e-12, abs_tol=1e-12)

    # C-level bounds checks: short nodes_list or negative indices must raise ValueError, never crash
    csr = bg.get_csr("weight")
    with pytest.raises(ValueError):
        csr.solve([], [0])
    with pytest.raises(ValueError):
        csr.shortest_path_p2p([], 0, 1)
    with pytest.raises(ValueError):
        csr.shortest_path_p2p(bg.nodes, -1, 1)
    with pytest.raises(ValueError):
        csr.ego_nodes([], 0, 1.0)
    with pytest.raises(ValueError):
        csr.ego_nodes(bg.nodes, -1, 1.0)
    with pytest.raises(ValueError):
        csr.voronoi([], [0])
