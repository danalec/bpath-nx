#!/usr/bin/env python3
"""
Reproducible benchmark comparing NetworkX 3.x pure-Python (`backend="networkx"`)
against `bpath-nx` (`backend="bpath"`, C99 Dial2 + IEEE-754 Radix Heap + sparse query).
"""

import json
import math
import platform
import random
import statistics
import time
from pathlib import Path
import networkx as nx
import bpath_nx

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "results" / "bpath_nx_bench.json"


def build_grid(w: int, h: int, float_wide: bool) -> nx.Graph:
    G = nx.Graph()
    rng = random.Random(2026 if float_wide else 1337)
    edges = []
    for y in range(h):
        row = y * w
        for x in range(w):
            u = row + x
            if x + 1 < w:
                wt = 10.0 ** (rng.random() * 6.0 - 2.0) if float_wide else float(rng.randint(1, 100))
                edges.append((u, u + 1, wt))
            if y + 1 < h:
                wt = 10.0 ** (rng.random() * 6.0 - 2.0) if float_wide else float(rng.randint(1, 100))
                edges.append((u, u + w, wt))
    G.add_weighted_edges_from(edges)
    return G


def bench_fn(fn, warmup: int, reps: int):
    for _ in range(warmup):
        res = fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(times), 3), res


def run_suite(label: str, G: nx.Graph, src: int, tgt: int, seeds: list[int], cutoff: float, reps: int):
    print(f"\n=== {label} (n={G.number_of_nodes():,}, m={G.number_of_edges():,} undir / {2*G.number_of_edges():,} arcs) ===")

    # Pre-warm NetworkX backend cache on G once and measure one-time CSR conversion cost
    t0 = time.perf_counter()
    bg = bpath_nx.from_networkx(G, weight="weight")
    convert_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(f"  One-time NetworkX -> C99 CSR conversion: {convert_ms:.2f} ms")

    # Prime G.__networkx_cache__ via one call
    _ = nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="bpath")

    results = {"label": label, "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "convert_ms": convert_ms, "workloads": {}}

    # 1. Unbounded SSSP lengths (single_source_dijkstra_path_length)
    nx_ms, nx_d = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, backend="networkx"), 1, reps)
    bp_ms, bp_d = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, backend="bpath"), 1, reps)
    assert len(nx_d) == len(bp_d) and all(math.isclose(nx_d[k], bp_d[k], rel_tol=1e-9, abs_tol=1e-9) for k in (src, tgt))
    sp = round(nx_ms / bp_ms, 2)
    print(f"  SSSP path_length (all {len(bp_d):,} nodes):  nx={nx_ms:8.2f} ms | bpath={bp_ms:7.2f} ms ({sp:6.1f}x)")
    results["workloads"]["sssp_lengths"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": len(bp_d)}

    # 2. Point-to-point shortest path (dijkstra_path)
    nx_ms, nx_p = bench_fn(lambda: nx.dijkstra_path(G, src, tgt, backend="networkx"), 1, reps)
    bp_ms, bp_p = bench_fn(lambda: nx.dijkstra_path(G, src, tgt, backend="bpath"), 1, reps)
    assert nx_p[0] == bp_p[0] == src and nx_p[-1] == bp_p[-1] == tgt
    sp = round(nx_ms / bp_ms, 2)
    print(f"  Point-to-point dijkstra_path:         nx={nx_ms:8.2f} ms | bpath={bp_ms:7.2f} ms ({sp:6.1f}x)")
    results["workloads"]["p2p_path"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "path_len": len(bp_p)}

    # 3. Single-source bounded isochrone (single_source_dijkstra_path_length with cutoff)
    nx_ms, nx_c = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="networkx"), 1, reps)
    bp_ms, bp_c = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="bpath"), 2, reps * 3)
    assert set(nx_c.keys()) == set(bp_c.keys())
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Bounded 1-src isochrone ({len(bp_c):4,} nodes): nx={nx_ms:8.2f} ms | bpath={bp_ms:7.3f} ms ({sp:6.1f}x)")
    results["workloads"]["iso_1src"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": len(bp_c)}

    # 4. 10-source bounded isochrone (multi_source_dijkstra_path_length with cutoff)
    nx_ms, nx_m = bench_fn(lambda: nx.multi_source_dijkstra_path_length(G, seeds, cutoff=cutoff, backend="networkx"), 1, reps)
    bp_ms, bp_m = bench_fn(lambda: nx.multi_source_dijkstra_path_length(G, seeds, cutoff=cutoff, backend="bpath"), 2, reps * 3)
    assert set(nx_m.keys()) == set(bp_m.keys())
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Bounded 10-src isochrone ({len(bp_m):4,} nodes): nx={nx_ms:8.2f} ms | bpath={bp_ms:7.3f} ms ({sp:6.1f}x)")
    results["workloads"]["iso_10src"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": len(bp_m)}

    # 5. Weighted ego_graph (radius = cutoff)
    nx_ms, nx_e = bench_fn(lambda: nx.ego_graph(G, src, radius=cutoff, distance="weight", backend="networkx"), 1, reps)
    bp_ms, bp_e = bench_fn(lambda: nx.ego_graph(G, src, radius=cutoff, distance="weight", backend="bpath"), 2, reps * 2)
    assert set(nx_e.nodes()) == set(bp_e.nodes())
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Weighted ego_graph ({bp_e.number_of_nodes():4,} nodes):      nx={nx_ms:8.2f} ms | bpath={bp_ms:7.3f} ms ({sp:6.1f}x)")
    results["workloads"]["ego_graph"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": bp_e.number_of_nodes()}

    # 6. 10-seed full Voronoi catchment via bpath_nx.voronoi(bg, seeds)
    vor_ms, (vor_near, _) = bench_fn(lambda: bpath_nx.voronoi(bg, seeds), 1, reps)
    print(f"  10-seed full Voronoi ({len(vor_near):,} nodes):  bpath={vor_ms:7.2f} ms")
    results["workloads"]["voronoi_10seed"] = {"bpath_ms": vor_ms, "nodes_settled": len(vor_near)}

    return results


def main():
    nx.config.warnings_to_ignore.add("cache")
    (REPO / "results").mkdir(parents=True, exist_ok=True)
    w, h = 320, 320  # 102,400 nodes, 204,160 undirected edges (408,320 directed arcs)
    src = (h // 2) * w + (w // 2)
    tgt = (h - 20) * w + (w - 20)
    seeds = [((y * h) // 11) * w + ((x * w) // 11) for y, x in [(2,2),(2,5),(2,8),(5,2),(5,5),(5,8),(8,2),(8,5),(8,8),(9,4)]]

    g_int = build_grid(w, h, float_wide=False)
    r_int = run_suite("Road Grid 102K (int weights [1..100])", g_int, src, tgt, seeds, cutoff=700.0, reps=5)

    g_flt = build_grid(w, h, float_wide=True)
    r_flt = run_suite("Road Grid 102K (float 10^6 dynamic range)", g_flt, src, tgt, seeds, cutoff=10.0, reps=5)

    # Denser network (50,000 nodes, ~500,000 undirected edges / 1,000,000 directed arcs, avg deg 20)
    rng = random.Random(777)
    n_d = 50_000
    g_dense = nx.Graph()
    g_dense.add_nodes_from(range(n_d))
    dense_edges = [
        (rng.randrange(n_d), rng.randrange(n_d), round(rng.random() * 100.0 + 0.1, 2))
        for _ in range(500_000)
    ]
    g_dense.add_weighted_edges_from((u, v, w_) for u, v, w_ in dense_edges if u != v)
    r_dense = run_suite(
        "Random Network 50K (avg deg 20, ~1M arcs)",
        g_dense, 0, 25_000, list(range(0, 5000, 500)), cutoff=18.0, reps=3
    )

    cpu = platform.processor() or "x86_64"
    try:
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    payload = {
        "environment": {
            "python": platform.python_version(),
            "networkx": nx.__version__,
            "bpath_nx": bpath_nx.__version__,
            "cpu": cpu,
            "os": f"{platform.system()} {platform.release()}",
        },
        "suites": [r_int, r_flt, r_dense],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
