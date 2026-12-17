import math
import random
import networkx as nx
import pytest
import bpath_nx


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


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("use_str", [False, True])
def test_single_and_multi_source_dijkstra_equivalence(directed, use_str):
    G, nodes = _make_random_digraph(220, 900, seed=101, use_str_nodes=use_str)
    if not directed:
        G = G.to_undirected()

    src = nodes[0]
    tgt = nodes[150]
    srcs = [nodes[0], nodes[50], nodes[120]]

    # 1. single_source_dijkstra_path_length (unbounded & bounded cutoff)
    for cutoff in [None, 35.0, 0.0]:
        ref = nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="networkx")
        got = nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="bpath")
        assert set(ref.keys()) == set(got.keys())
        for k in ref:
            assert math.isclose(ref[k], got[k], rel_tol=1e-12, abs_tol=1e-12)

    # 2. single_source_dijkstra (lengths + paths)
    ref_d, ref_p = nx.single_source_dijkstra(G, src, cutoff=40.0, backend="networkx")
    got_d, got_p = nx.single_source_dijkstra(G, src, cutoff=40.0, backend="bpath")
    assert set(ref_d.keys()) == set(got_d.keys()) == set(got_p.keys())
    for k, path in got_p.items():
        assert path[0] == src and path[-1] == k
        # Recompute path weight on G and verify exactness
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

    # 4. multi_source_dijkstra_path_length & multi_source_dijkstra
    ref_m = nx.multi_source_dijkstra_path_length(G, srcs, cutoff=30.0, backend="networkx")
    got_m = nx.multi_source_dijkstra_path_length(G, srcs, cutoff=30.0, backend="bpath")
    assert set(ref_m.keys()) == set(got_m.keys())
    for k in ref_m:
        assert math.isclose(ref_m[k], got_m[k], rel_tol=1e-12, abs_tol=1e-12)

    ref_md, _ = nx.multi_source_dijkstra(G, srcs, target=tgt, backend="networkx")
    got_md, got_mp = nx.multi_source_dijkstra(G, srcs, target=tgt, backend="bpath")
    assert math.isclose(ref_md, got_md, rel_tol=1e-12, abs_tol=1e-12)
    assert got_mp[0] in srcs and got_mp[-1] == tgt


def test_ego_graph_weighted_and_unweighted():
    G, nodes = _make_random_digraph(180, 650, seed=77)
    center = nodes[10]

    for dist_key, radius in [(None, 2), ("weight", 25.0)]:
        for center_flag in [True, False]:
            ref = nx.ego_graph(
                G, center, radius=radius, center=center_flag, distance=dist_key, backend="networkx"
            )
            got = nx.ego_graph(
                G, center, radius=radius, center=center_flag, distance=dist_key, backend="bpath"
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


def test_cache_invalidation_on_graph_mutation_and_errors():
    G = nx.DiGraph()
    G.add_edge("A", "B", weight=10.0)
    G.add_edge("B", "C", weight=10.0)
    G.add_node("ISOLATED")

    assert nx.dijkstra_path_length(G, "A", "C", backend="bpath") == 20.0
    # Mutate graph: add shortcut A -> C of weight 3.0; NetworkX cache must auto-invalidate!
    G.add_edge("A", "C", weight=3.0)
    assert nx.dijkstra_path_length(G, "A", "C", backend="bpath") == 3.0

    with pytest.raises(nx.NetworkXNoPath):
        nx.dijkstra_path(G, "A", "ISOLATED", backend="bpath")
    with pytest.raises(nx.NodeNotFound):
        nx.dijkstra_path(G, "MISSING", "C", backend="bpath")

    # Negative weights rejected cleanly
    G_neg = nx.DiGraph()
    G_neg.add_edge(0, 1, weight=-2.0)
    with pytest.raises(ValueError):
        nx.dijkstra_path_length(G_neg, 0, 1, backend="bpath")
