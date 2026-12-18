#!/usr/bin/env python3
"""
Reproducible benchmark comparing NetworkX 3.x pure-Python (`backend="networkx"`)
against `bpath-nx` v0.2 (`backend="bpath"`, C99 Dial2 SWAR + Radix16 SIMD +
Bidirectional Dijkstra + Bi-ALT Landmarks + Compact float32 + Road Routing).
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


def run_suite(
    label: str,
    G: nx.Graph,
    src: int,
    tgt: int,
    seeds: list[int],
    cutoff: float,
    reps: int,
    run_alt: bool = False,
):
    print(f"\n=== {label} (n={G.number_of_nodes():,}, m={G.number_of_edges():,} undir / {2*G.number_of_edges():,} arcs) ===")

    t0 = time.perf_counter()
    bg = bpath_nx.from_networkx(G, weight="weight")
    convert_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    full_bytes = bg.memory_bytes("weight")
    cg = bg.to_compact("weight")
    compact_bytes = cg.memory_bytes()
    ram_pct = round((1.0 - compact_bytes / full_bytes) * 100.0, 1)
    print(
        f"  One-time NetworkX -> C99 CSR conversion: {convert_ms:.2f} ms | "
        f"CSR RAM: {full_bytes / 1048576:.2f} MiB -> Compact f32: {compact_bytes / 1048576:.2f} MiB (-{ram_pct}%)"
    )

    # Prime G.__networkx_cache__ via one call
    _ = nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="bpath")

    results = {
        "label": label,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "convert_ms": convert_ms,
        "csr_bytes": full_bytes,
        "compact_bytes": compact_bytes,
        "compact_ram_reduction_pct": ram_pct,
        "workloads": {},
    }

    # 1. Unbounded SSSP lengths (single_source_dijkstra_path_length)
    nx_ms, nx_d = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, backend="networkx"), 1, reps)
    bp_ms, bp_d = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, backend="bpath"), 1, reps)
    assert len(nx_d) == len(bp_d) and all(math.isclose(nx_d[k], bp_d[k], rel_tol=1e-9, abs_tol=1e-9) for k in (src, tgt))
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  SSSP path_length (all {len(bp_d):,} nodes):  nx={nx_ms:8.2f} ms | bpath={bp_ms:7.2f} ms ({sp:6.1f}x)")
    results["workloads"]["sssp_lengths"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": len(bp_d)}

    # 2. Point-to-point shortest path (dijkstra_path -> v0.2 bpath_shortest_path_ws)
    nx_ms, nx_p = bench_fn(lambda: nx.dijkstra_path(G, src, tgt, backend="networkx"), 1, reps)
    bp_ms, bp_p = bench_fn(lambda: nx.dijkstra_path(G, src, tgt, backend="bpath"), 1, reps)
    assert nx_p[0] == bp_p[0] == src and nx_p[-1] == bp_p[-1] == tgt
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Point-to-point dijkstra_path:         nx={nx_ms:8.2f} ms | bpath={bp_ms:7.2f} ms ({sp:6.1f}x)")
    results["workloads"]["p2p_path"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "path_len": len(bp_p)}

    # 3. Bidirectional Dijkstra (nx.bidirectional_dijkstra)
    nx_bi_ms, (nx_bi_d, _) = bench_fn(lambda: nx.bidirectional_dijkstra(G, src, tgt, backend="networkx"), 1, reps)
    bp_bi_ms, (bp_bi_d, bp_bi_p) = bench_fn(lambda: nx.bidirectional_dijkstra(G, src, tgt, backend="bpath"), 1, reps)
    assert math.isclose(nx_bi_d, bp_bi_d, rel_tol=1e-9, abs_tol=1e-9)
    sp_bi = round(nx_bi_ms / max(bp_bi_ms, 1e-6), 2)
    print(f"  Bidirectional Dijkstra P2P:           nx={nx_bi_ms:8.2f} ms | bpath={bp_bi_ms:7.2f} ms ({sp_bi:6.1f}x)")
    results["workloads"]["bidir_p2p"] = {"nx_ms": nx_bi_ms, "bpath_ms": bp_bi_ms, "speedup": sp_bi, "path_len": len(bp_bi_p)}

    # 4. Goal-directed Bi-ALT(16) with peripheral landmarks
    if run_alt:
        t0 = time.perf_counter()
        lm = bg.build_landmarks(k=16, weight="weight")
        lm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        alt_ms, alt_p = bench_fn(lambda: bpath_nx.bidirectional_alt_path(bg, src, tgt, landmarks=lm), 2, reps * 3)
        alt_d = bpath_nx.bidirectional_alt_path_length(bg, src, tgt, landmarks=lm)
        assert math.isclose(nx_bi_d, alt_d, rel_tol=1e-9, abs_tol=1e-9)
        sp_alt_nx = round(nx_bi_ms / max(alt_ms, 1e-6), 1)
        sp_alt_uni = round(bp_ms / max(alt_ms, 1e-6), 1)
        print(
            f"  Bi-ALT(16) P2P (prep {lm_ms:5.1f} ms):     nx={nx_bi_ms:8.2f} ms | bpath={alt_ms:7.3f} ms "
            f"({sp_alt_nx:6.1f}x vs nx, {sp_alt_uni:5.1f}x vs uni)"
        )
        results["workloads"]["bi_alt_16"] = {
            "nx_ms": nx_bi_ms,
            "bpath_ms": alt_ms,
            "landmarks_build_ms": lm_ms,
            "speedup_vs_nx": sp_alt_nx,
            "speedup_vs_uni": sp_alt_uni,
            "path_len": len(alt_p),
        }

    # 5. Single-source bounded isochrone (single_source_dijkstra_path_length with cutoff)
    nx_ms, nx_c = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="networkx"), 1, reps)
    bp_ms, bp_c = bench_fn(lambda: nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff, backend="bpath"), 2, reps * 3)
    assert set(nx_c.keys()) == set(bp_c.keys())
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Bounded 1-src isochrone ({len(bp_c):4,} nodes): nx={nx_ms:8.2f} ms | bpath={bp_ms:7.3f} ms ({sp:6.1f}x)")
    results["workloads"]["iso_1src"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": len(bp_c)}

    # 6. 10-source bounded isochrone (multi_source_dijkstra_path_length with cutoff)
    nx_ms, nx_m = bench_fn(lambda: nx.multi_source_dijkstra_path_length(G, seeds, cutoff=cutoff, backend="networkx"), 1, reps)
    bp_ms, bp_m = bench_fn(lambda: nx.multi_source_dijkstra_path_length(G, seeds, cutoff=cutoff, backend="bpath"), 2, reps * 3)
    assert set(nx_m.keys()) == set(bp_m.keys())
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Bounded 10-src isochrone ({len(bp_m):4,} nodes): nx={nx_ms:8.2f} ms | bpath={bp_ms:7.3f} ms ({sp:6.1f}x)")
    results["workloads"]["iso_10src"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": len(bp_m)}

    # 7. Compact float32 sublinear driving_distance (1-src)
    cmp_ms, cmp_c = bench_fn(lambda: cg.driving_distance([src], budget=cutoff), 2, reps * 3)
    print(f"  Compact f32 driving_dist ({len(cmp_c):4,} nodes):               bpath={cmp_ms:7.3f} ms")
    results["workloads"]["compact_driving_dist"] = {"bpath_ms": cmp_ms, "nodes_settled": len(cmp_c)}

    # 8. Weighted ego_graph (radius = cutoff)
    nx_ms, nx_e = bench_fn(lambda: nx.ego_graph(G, src, radius=cutoff, distance="weight", backend="networkx"), 1, reps)
    bp_ms, bp_e = bench_fn(lambda: nx.ego_graph(G, src, radius=cutoff, distance="weight", backend="bpath"), 2, reps * 2)
    assert set(nx_e.nodes()) == set(bp_e.nodes())
    sp = round(nx_ms / max(bp_ms, 1e-6), 2)
    print(f"  Weighted ego_graph ({bp_e.number_of_nodes():4,} nodes):      nx={nx_ms:8.2f} ms | bpath={bp_ms:7.3f} ms ({sp:6.1f}x)")
    results["workloads"]["ego_graph"] = {"nx_ms": nx_ms, "bpath_ms": bp_ms, "speedup": sp, "nodes_settled": bp_e.number_of_nodes()}

    # 9. 10-seed full Voronoi catchment via bpath_nx.voronoi(bg, seeds)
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

    print(f"bpath-nx {bpath_nx.__version__} | detected SIMD kernel: {bpath_nx.detected_kernel()} ({bpath_nx.supported_kernels()})")

    g_int = build_grid(w, h, float_wide=False)
    r_int = run_suite("Road Grid 102K (int weights [1..100])", g_int, src, tgt, seeds, cutoff=700.0, reps=5, run_alt=True)

    g_flt = build_grid(w, h, float_wide=True)
    r_flt = run_suite("Road Grid 102K (float 10^6 dynamic range)", g_flt, src, tgt, seeds, cutoff=10.0, reps=5, run_alt=True)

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
        g_dense, 0, 25_000, list(range(0, 5000, 500)), cutoff=18.0, reps=3, run_alt=False
    )

    # Urban 50-hop Real-World Routing probe on 102K int grid (turns + FIFO time-dependent)
    bg_int = bpath_nx.from_networkx(g_int, weight="weight")
    s_urb = (h // 2) * w + (w // 2)
    t_urb = (h // 2 + 25) * w + (w // 2 + 25)  # 50 Manhattan hops
    forbidden_turns = [
        ((h // 2 + i) * w + (w // 2 + i), (h // 2 + i) * w + (w // 2 + i + 1), (h // 2 + i + 1) * w + (w // 2 + i + 1))
        for i in range(1, 20)
    ]
    tt = bpath_nx.TurnTable(bg_int, forbidden=forbidden_turns, u_turn_penalty=100.0)
    turns_ms, (turns_d, turns_p) = bench_fn(
        lambda: bpath_nx.shortest_path_with_turns(bg_int, s_urb, t_urb, tt), 2, 10
    )

    rush_prof = bpath_nx.TravelProfile([(0.0, 10.0), (8.0, 35.0), (18.0, 25.0), (30.0, 15.0)], period=40.0)
    pset = bg_int.build_profile_set({}, default_profile=rush_prof, weight="weight")
    td_ms, (td_arr, td_p) = bench_fn(
        lambda: bpath_nx.shortest_path_time_dependent(bg_int, s_urb, t_urb, pset, departure_time=8.0), 2, 10
    )
    print(f"\n=== Urban 50-hop Road Routing (102K grid) ===")
    print(f"  Turn-Restricted Arc-State P2P:        bpath={turns_ms:7.3f} ms (dist={turns_d:.1f}, hops={len(turns_p)})")
    print(f"  FIFO Periodic Time-Dependent P2P:     bpath={td_ms:7.3f} ms (arr={td_arr:.1f}, hops={len(td_p)})")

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
            "simd_kernel": bpath_nx.detected_kernel(),
            "cpu": cpu,
            "os": f"{platform.system()} {platform.release()}",
        },
        "suites": [r_int, r_flt, r_dense],
        "road_routing_50hop": {
            "turns_p2p_ms": turns_ms,
            "turns_dist": turns_d,
            "turns_hops": len(turns_p),
            "fifo_td_p2p_ms": td_ms,
            "fifo_td_arrival": td_arr,
            "fifo_td_hops": len(td_p),
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
