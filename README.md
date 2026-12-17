# `bpath-nx`

**Official NetworkX 3.x backend plugin (`backend="bpath"`) powered by the exact C99 [`bpath`](https://github.com/danalec/bpath) shortest-path engine (2-level bitmap Dial ring + IEEE-754 Base-16/Base-2 monotone Radix Heap + sublinear `O(|V_B| + |E_B|)` sparse queries).**

[![CI](https://github.com/danalec/bpath-nx/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-nx/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-nx/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-nx/actions/workflows/codeql.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

`bpath-nx` plugs straight into **NetworkX 3.3+** via the official `networkx.backends` entry point with **zero extra runtime dependencies** (pure CPython C99 extension, no NumPy or Cython required). NetworkX automatically caches the converted C99 CSR graph inside `G.__networkx_cache__` and invalidates it whenever `G` is mutated via standard NetworkX methods.

- **Thread-safe GIL-released execution** (`Py_BEGIN_ALLOW_THREADS`) with per-call workspace checkout so concurrent threads sharing a cached graph run safely in parallel.
- **In-C result dictionary & path list construction** directly from `bpath_query_sparse_ws` monotone settled output.
- **11 dispatched NetworkX algorithms** (including `GraphView`/subgraph views and hidden `None` edge weights) + single-pass multi-source `bpath_nx.voronoi`.

---

## Verified Benchmarks vs. Pure-Python NetworkX 3.7

Measured on bare-metal **CachyOS Linux** (AMD Ryzen 7 255, Linux 7.3.8-1-cachyos, CPython 3.14.10, NetworkX 3.7) via `python -B tools/bench_nx.py` (full dataset: [`results/bpath_nx_bench.json`](results/bpath_nx_bench.json)). Every query verified exact against `backend="networkx"` (`rel_tol=1e-9`).

### 1. Random Network — `50,000` nodes · `999,782` directed arcs (avg deg `20`)

One-time NetworkX `G._adj` → C99 CSR conversion: **`734.7 ms`**.

| NetworkX Call (`backend="bpath"` vs `"networkx"`) | Pure NetworkX 3.7 | `bpath-nx` (cached CSR) | Speedup |
| --- | ---: | ---: | ---: |
| `nx.dijkstra_path(G, s, t)` (P2P) | `404.19 ms` | **`3.80 ms`** | **`106.4×`** |
| `nx.single_source_dijkstra_path_length(G, s)` (all 50K nodes) | `2,146.92 ms` | **`29.25 ms`** | **`73.4×`** |
| `nx.multi_source_dijkstra_path_length(G, 10 seeds, cutoff=18)` | `3.49 ms` | **`0.054 ms`** | **`64.7×`** |
| `nx.single_source_dijkstra_path_length(G, s, cutoff=18)` | `0.39 ms` | **`0.016 ms`** | **`24.1×`** |
| `bpath_nx.voronoi(bg, 10 seeds)` (all 50K nodes) | — | **`23.69 ms`** | single pass |

### 2. Sparse Road Grids — `102,400` nodes · `408,320` directed arcs

One-time NetworkX `G._adj` → C99 CSR conversion: **`35.5–36.5 ms`**.

| Workload | Pure NetworkX 3.7 | `bpath-nx` (cached CSR) | Speedup |
| --- | ---: | ---: | ---: |
| **Int `[1..100]`** `nx.dijkstra_path(G, s, t)` | `336.64 ms` | **`12.59 ms`** | **`26.8×`** |
| **Int `[1..100]`** 1-src isochrone (`863` nodes) | `1.86 ms` | **`0.071 ms`** | **`26.1×`** |
| **Int `[1..100]`** 10-src isochrone (`10,791` nodes) | `40.74 ms` | **`2.55 ms`** | **`16.0×`** |
| **Float $10^6\times$ span** `nx.dijkstra_path(G, s, t)` | `647.64 ms` | **`15.27 ms`** | **`42.4×`** |
| **Float $10^6\times$ span** full 102K SSSP | `793.72 ms` | **`51.46 ms`** | **`15.4×`** |

> **Honest performance note:** On full-graph `single_source_dijkstra_path_length` over 102,400 nodes, C99 `bpath` itself finishes in a few milliseconds; most of the remaining wall time is CPython allocating 102,400 `PyFloatObject` instances and inserting them into the returned Python `dict`. Similarly, `ego_graph` extracts the in-radius node set in microseconds in C99, while `orig.subgraph(nodes).copy()` constructs the returned Python `nx.Graph` copy.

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
dists = nx.single_source_dijkstra_path_length(G, (100, 100), cutoff=25.0, backend="bpath")
multi = nx.multi_source_dijkstra_path_length(G, [(0, 0), (199, 199)], cutoff=30.0, backend="bpath")
ego = nx.ego_graph(G, (100, 100), radius=15.0, distance="weight", backend="bpath")
```

Or enable automatically across any existing NetworkX script with **zero code changes**:

```bash
NETWORKX_BACKEND_PRIORITY=bpath python your_script.py
```

### Multi-Source Voronoi Catchment Partitioning

```python
import bpath_nx

bg = bpath_nx.from_networkx(G, weight="weight")
nearest_seed, dists = bpath_nx.voronoi(bg, seeds=[(0, 0), (0, 199), (199, 0), (199, 199)])
```

### Supported NetworkX Functions (`backend="bpath"`)

`single_source_dijkstra_path_length`, `single_source_dijkstra_path`, `single_source_dijkstra`, `multi_source_dijkstra_path_length`, `multi_source_dijkstra_path`, `multi_source_dijkstra`, `dijkstra_path`, `dijkstra_path_length`, `shortest_path` (`method="dijkstra"` with `source`), `shortest_path_length` (`method="dijkstra"` with `source`), and `ego_graph`.

Unsupported cases (MultiGraphs, callable weights, all-pairs `shortest_path` without `source`) fall back cleanly via `BackendInterface.can_run`.

---

## Testing

```bash
pip install -e . pytest
pytest -v
python -B tools/bench_nx.py
```

---

## License

Licensed exclusively under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)). Built on top of [`danalec/bpath`](https://github.com/danalec/bpath) (Apache-2.0).
