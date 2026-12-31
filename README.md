# `bpath-nx`

**Official NetworkX 3.x backend plugin (`backend="bpath"`) powered by the exact C99 [`bpath` v0.2](https://github.com/danalec/bpath) shortest-path, goal-directed `ALT`/`Bi-ALT`, real-world road-routing, and continental `float32` compact engine — with runtime `CPUID`/`XGETBV` SIMD dispatch.**

[![CI](https://github.com/danalec/bpath-nx/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-nx/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-nx/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-nx/actions/workflows/codeql.yml)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/danalec/bpath-nx?style=flat&color=yellow)](https://github.com/danalec/bpath-nx/stargazers)

`bpath-nx` plugs straight into **NetworkX 3.3+** via the official `networkx.backends` entry point with **zero extra runtime dependencies** (pure CPython C99 extension with `deps/bpath` compiled directly inside `_bpath_ext` — no external shared library, NumPy, or Cython required). NetworkX automatically caches the converted C99 CSR graph inside `G.__networkx_cache__` and invalidates it whenever `G` is mutated via standard NetworkX methods.

- **Runtime SIMD dispatch** (`AVX-512VL` → `AVX2+BMI1/2` → `SSE2`/`NEON` → 64-bit `SWAR`) probed automatically at runtime while keeping default builds 100% portable (`bpath_nx.detected_kernel()`).
- **Thread-safe GIL-released execution** (`Py_BEGIN_ALLOW_THREADS`) with per-call workspace checkout so concurrent threads sharing a cached graph run safely in parallel.
- **18 dispatched NetworkX algorithms** (including `bidirectional_dijkstra`, `astar_path*`, `has_path`, `single_source_shortest_path*`, `GraphView`/subgraph views, and hidden `None` edge weights) + **goal-directed `ALT`/`Bi-ALT`**, **continental `8 B/arc` `float32` compact mode (-47–49% RAM)**, **arc-state turn restrictions (with P-loops)**, **FIFO time-dependent profiles**, and single-pass **`voronoi`**.

---

## Verified Benchmarks vs. Pure-Python NetworkX 3.7

Measured on bare-metal **CachyOS Linux** (AMD Ryzen 7 255, Linux 7.3.8-1-cachyos, runtime kernel `avx512`, CPython 3.14.10, NetworkX 3.7) via `python -B tools/bench_nx.py` (full dataset: [`results/bpath_nx_bench.json`](results/bpath_nx_bench.json)). Every query verified exact against `backend="networkx"` (`rel_tol=1e-9`).

### 1. Random Network — `50,000` nodes · `999,782` directed arcs (avg deg `20`)

CSR RAM: `15.45 MiB` → Compact `float32`: **`7.82 MiB` (`-49.4%`)**.

| Call (`backend="bpath"` vs `"networkx"`) | Pure NetworkX 3.7 | `bpath-nx` v0.2 (cached CSR) | Speedup |
| --- | ---: | ---: | ---: |
| `nx.dijkstra_path(G, s, t)` (P2P `Dial2 u32` / `Radix16`) | `409.21 ms` | **`3.00 ms`** | **`136.6×`** |
| `nx.single_source_dijkstra_path_length(G, s)` (all 50K) | `2,512.98 ms` | **`19.02 ms`** | **`132.2×`** |
| `nx.bidirectional_dijkstra(G, s, t)` (lazy `BiCsrGraph`) | `8.88 ms` | **`0.075 ms`** | **`118.5×`** |
| `nx.multi_source_dijkstra_path_length(G, 10 seeds, cutoff=18)` | `1.74 ms` | **`0.049 ms`** | **`35.6×`** |
| `nx.single_source_dijkstra_path_length(G, s, cutoff=18)` | `0.40 ms` | **`0.018 ms`** | **`22.4×`** |
| `cg.driving_distance([s], budget=18)` (Compact `f32`) | — | **`0.005 ms`** | sublinear `f32` |
| `bpath_nx.voronoi(bg, 10 seeds)` (all 50K nodes) | — | **`27.48 ms`** | single pass |

### 2. Sparse Road Grids — `102,400` nodes · `408,320` directed arcs

One-time NetworkX `G._adj` → C99 CSR conversion: **`37.3–39.3 ms`**. CSR RAM: `6.62 MiB` → Compact `float32`: **`3.51 MiB` (`-47.1%`)**.

| Workload | Pure NetworkX 3.7 | `bpath-nx` v0.2 (cached CSR) | Speedup |
| --- | ---: | ---: | ---: |
| **Int `[1..100]`** `bpath_nx.bidirectional_alt_path` (`Bi-ALT(16)`) | `91.67 ms` (bidir) | **`0.021 ms`** | **`4,365×`** (`335×` vs uni) |
| **Int `[1..100]`** `nx.bidirectional_dijkstra(G, s, t)` | `91.67 ms` | **`1.50 ms`** | **`61.2×`** |
| **Int `[1..100]`** `nx.dijkstra_path(G, s, t)` | `317.12 ms` | **`7.04 ms`** | **`45.1×`** |
| **Int `[1..100]`** 1-src isochrone (`863` nodes) | `1.27 ms` | **`0.053 ms`** | **`23.9×`** |
| **Float $10^6\times$ span** `bpath_nx.bidirectional_alt_path` (`Bi-ALT(16)`) | `89.62 ms` (bidir) | **`0.030 ms`** | **`2,988×`** (`309×` vs uni) |
| **Float $10^6\times$ span** `nx.bidirectional_dijkstra(G, s, t)` | `89.62 ms` | **`1.67 ms`** | **`53.8×`** |
| **Float $10^6\times$ span** `nx.dijkstra_path(G, s, t)` | `399.77 ms` | **`9.27 ms`** | **`43.1×`** |
| **Urban 50-hop** FIFO periodic time-dependent P2P (`bpath_nx`) | — | **`0.167 ms`** | GIL-free C99 |
| **Urban 50-hop** Turn-restricted arc-state P2P (`bpath_nx`) | — | **`0.636 ms`** | zero line-graph blowup |

> **Honest performance note:** On full-graph `single_source_dijkstra_path_length` over 102,400 nodes, C99 `bpath` finishes in a few milliseconds; most of the remaining wall time is CPython allocating 102,400 `PyFloatObject` instances and inserting them into the returned Python `dict`. Similarly, `ego_graph` extracts the in-radius node set in microseconds in C99, while `orig.subgraph(nodes).copy()` constructs the returned Python `nx.Graph` copy.

---

## Quick Start

### Install from Source

```bash
git clone --recurse-submodules https://github.com/danalec/bpath-nx.git
cd bpath-nx
pip install .
```

### Use via Official NetworkX 3.x Backend Dispatch

```python
import networkx as nx

G = nx.grid_2d_graph(200, 200)
for u, v in G.edges():
    G[u][v]["weight"] = 1.5

# Explicit backend argument
path = nx.dijkstra_path(G, (0, 0), (199, 199), backend="bpath")
dist, bi_path = nx.bidirectional_dijkstra(G, (0, 0), (199, 199), backend="bpath")
ok = nx.has_path(G, (0, 0), (199, 199), backend="bpath")
dists = nx.single_source_dijkstra_path_length(G, (100, 100), cutoff=25.0, backend="bpath")
multi = nx.multi_source_dijkstra_path_length(G, [(0, 0), (199, 199)], cutoff=30.0, backend="bpath")
ego = nx.ego_graph(G, (100, 100), radius=15.0, distance="weight", backend="bpath")
```

Or enable automatically across any existing NetworkX script with **zero code changes**:

```bash
NETWORKX_BACKEND_PRIORITY=bpath python your_script.py
```

### Goal-Directed `Bi-ALT`, Compact `float32`, Road Routing & Voronoi (`bpath_nx`)

```python
import bpath_nx

print("SIMD tier:", bpath_nx.detected_kernel(), bpath_nx.supported_kernels())

bg = bpath_nx.from_networkx(G, weight="weight")

# 1. Precompute peripheral landmarks once, then run sub-millisecond Bi-ALT queries
lm = bg.build_landmarks(k=16, weight="weight")
fast_path = bpath_nx.bidirectional_alt_path(bg, (0, 0), (199, 199), landmarks=lm)

# 2. Continental 8 B/arc float32 compact mode (~47-49% less CSR RAM)
cg = bpath_nx.from_networkx_compact(G, weight="weight")
iso = cg.driving_distance([(100, 100)], budget=25.0)
nearest_seed, dists = cg.voronoi([(0, 0), (0, 199), (199, 0), (199, 199)])

# 3. Edge-based turn restrictions & penalties (supports P-loops, no line-graph blowup)
turns = bpath_nx.TurnTable(bg, forbidden=[((0, 0), (0, 1), (1, 1))], u_turn_penalty=100.0)
cost, turn_path = bpath_nx.shortest_path_with_turns(bg, (0, 0), (10, 10), turns)

# 4. Periodic FIFO time-dependent routing (validated slope >= -1.0, GIL-free C99)
rush = bpath_nx.TravelProfile([(0.0, 1.5), (8.0, 6.0), (20.0, 2.5)], period=36.0)
pset = bg.build_profile_set({((0, 0), (0, 1)): rush}, weight="weight")
arrival, td_path = bpath_nx.shortest_path_time_dependent(bg, (0, 0), (10, 10), pset, departure_time=8.0)
```

### Supported NetworkX Functions (`backend="bpath"`)

18 dispatched functions: `single_source_dijkstra_path_length`, `single_source_dijkstra_path`, `single_source_dijkstra`, `multi_source_dijkstra_path_length`, `multi_source_dijkstra_path`, `multi_source_dijkstra`, `dijkstra_path`, `dijkstra_path_length`, `bidirectional_dijkstra`, `bidirectional_shortest_path`, `astar_path` (`heuristic=None`), `astar_path_length` (`heuristic=None`), `shortest_path` (`method="dijkstra"` or unweighted, with `source`), `shortest_path_length` (`method="dijkstra"` or unweighted, with `source`), `single_source_shortest_path`, `single_source_shortest_path_length`, `has_path`, and `ego_graph`.

Unsupported cases (MultiGraphs, callable weights/heuristics, all-pairs `shortest_path` without `source`) fall back cleanly via `BackendInterface.can_run`.

---

## Testing

```bash
pip install -e . pytest
pytest -v
python -B tools/bench_nx.py
```

---

## License

Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`). Built on top of [`danalec/bpath`](https://github.com/danalec/bpath) v0.2.0 (AGPL-3.0 + Commercial).

## Star History

<a href="https://star-history.com/#danalec/bpath-nx&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-nx&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-nx&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/bpath-nx&type=Date">
</picture>
</a>
