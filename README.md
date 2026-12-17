# `bpath-nx`

**Official NetworkX 3.x backend plugin (`backend="bpath"`) powered by the exact C99 [`bpath`](https://github.com/danalec/bpath) shortest-path engine (2-level bitmap Dial ring + IEEE-754 Base-16/Base-2 monotone Radix Heap + sublinear `O(|V_B| + |E_B|)` sparse queries).**

[![CI](https://github.com/danalec/bpath-nx/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-nx/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-nx/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-nx/actions/workflows/codeql.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

`bpath-nx` plugs straight into **NetworkX 3.3+** via the official `networkx.backends` entry point with **zero extra runtime dependencies** (pure CPython C99 extension, no NumPy or Cython required). NetworkX automatically caches the converted C99 CSR graph inside `G.__networkx_cache__` and invalidates it whenever `G` is mutated via standard NetworkX methods.

- **GIL released** (`Py_BEGIN_ALLOW_THREADS`) during C99 shortest-path execution.
- **In-C result dictionary & path list construction** directly from `bpath_query_sparse_ws` monotone settled output.
- **11 dispatched NetworkX algorithms** + single-pass multi-source `bpath_nx.voronoi`.

---

## Verified Benchmarks vs. Pure-Python NetworkX 3.7

Measured on an AMD Ryzen 9 7950X3D (Linux 6.18, CPython 3.14.6, NetworkX 3.7) via `python -B tools/bench_nx.py` (full dataset: [`results/bpath_nx_bench.json`](results/bpath_nx_bench.json)). Every query verified exact against `backend="networkx"` (`rel_tol=1e-9`).

### 1. Random Network — `50,000` nodes · `999,782` directed arcs (avg deg `20`)

One-time NetworkX `G._adj` → C99 CSR conversion: **`312.3 ms`**.

| NetworkX Call (`backend="bpath"` vs `"networkx"`) | Pure NetworkX 3.7 | `bpath-nx` (cached CSR) | Speedup |
| --- | ---: | ---: | ---: |
| `nx.dijkstra_path(G, s, t)` (P2P) | `230.71 ms` | **`2.92 ms`** | **`79.0×`** |
| `nx.single_source_dijkstra_path_length(G, s)` (all 50K nodes) | `753.99 ms` | **`12.83 ms`** | **`58.8×`** |
| `nx.multi_source_dijkstra_path_length(G, 10 seeds, cutoff=18)` | `1.37 ms` | **`0.051 ms`** | **`26.9×`** |
| `nx.single_source_dijkstra_path_length(G, s, cutoff=18)` | `0.31 ms` | **`0.014 ms`** | **`22.2×`** |
| `bpath_nx.voronoi(bg, 10 seeds)` (all 50K nodes) | — | **`13.83 ms`** | single pass |

### 2. Sparse Road Grids — `102,400` nodes · `408,320` directed arcs

One-time NetworkX `G._adj` → C99 CSR conversion: **`29.9–32.8 ms`**.

| Workload | Pure NetworkX 3.7 | `bpath-nx` (cached CSR) | Speedup |
| --- | ---: | ---: | ---: |
| **Int `[1..100]`** `nx.dijkstra_path(G, s, t)` | `196.74 ms` | **`6.78 ms`** | **`29.0×`** |
| **Int `[1..100]`** 10-src isochrone (`10,791` nodes) | `15.77 ms` | **`0.692 ms`** | **`22.8×`** |
| **Int `[1..100]`** 1-src isochrone (`863` nodes) | `0.80 ms` | **`0.036 ms`** | **`22.2×`** |
| **Float $10^6\times$ span** `nx.dijkstra_path(G, s, t)` | `211.39 ms` | **`6.92 ms`** | **`30.6×`** |
| **Float $10^6\times$ span** full 102K SSSP | `260.27 ms` | **`21.24 ms`** | **`12.3×`** |

> **Honest performance note:** On full-graph `single_source_dijkstra_path_length` over 102,400 nodes, C99 `bpath` itself finishes in ~5 ms; the remaining ~13–16 ms is CPython allocating 102,400 `PyFloatObject` instances and inserting them into the returned Python `dict`. Similarly, `ego_graph` extracts the in-radius node set in microseconds in C99, while `orig.subgraph(nodes).copy()` constructs the returned Python `nx.Graph` copy.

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
NETWORKX_AUTOMATIC_BACKENDS=bpath python your_script.py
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
