#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pythread.h>

#include "bpath.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  PyObject_HEAD
  bpath_graph g;
  PyThread_type_lock lock;
  bpath_workspace *ws;
  bpath_entry *buf;
} BpathCsrObject;

static void BpathCsr_dealloc(BpathCsrObject *self) {
  free(self->g.offset);
  free(self->g.edges);
  self->g.offset = NULL;
  self->g.edges = NULL;
  if (self->ws) {
    bpath_workspace_destroy(self->ws);
    self->ws = NULL;
  }
  free(self->buf);
  self->buf = NULL;
  if (self->lock) {
    PyThread_free_lock(self->lock);
    self->lock = NULL;
  }
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// Check out the cached (ws, buf) pair under self->lock, or allocate a fresh
// per-call pair when another thread or re-entrant Python callback holds it.
// Guarantees zero per-query allocations on the uncontended fast path AND full
// thread safety / re-entrancy safety with the GIL released.
static int csr_acquire_scratch(BpathCsrObject *self, bpath_workspace **out_ws,
                               bpath_entry **out_buf) {
  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;

  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  ws = self->ws;
  buf = self->buf;
  self->ws = NULL;
  self->buf = NULL;
  PyThread_release_lock(self->lock);

  if (ws != NULL && (self->g.n == 0 || buf != NULL)) {
    *out_ws = ws;
    *out_buf = buf;
    return 0;
  }

  // Fallback: allocate an exclusive scratch pair for this concurrent call.
  if (ws == NULL) {
    ws = bpath_workspace_create();
  }
  if (self->g.n > 0 && buf == NULL) {
    buf = (bpath_entry *)malloc((size_t)self->g.n * sizeof(bpath_entry));
  }
  if (ws == NULL || (self->g.n > 0 && buf == NULL)) {
    if (ws) {
      bpath_workspace_destroy(ws);
    }
    free(buf);
    PyErr_NoMemory();
    return -1;
  }
  *out_ws = ws;
  *out_buf = buf;
  return 0;
}

static void csr_release_scratch(BpathCsrObject *self, bpath_workspace *ws,
                                bpath_entry *buf) {
  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  if (self->ws == NULL) {
    self->ws = ws;
    self->buf = buf;
    ws = NULL;
    buf = NULL;
  }
  PyThread_release_lock(self->lock);

  if (ws != NULL) {
    bpath_workspace_destroy(ws);
  }
  free(buf);
}

static int check_nodes_list(PyObject *nodes_list, node_t n) {
  if (PyList_GET_SIZE(nodes_list) < (Py_ssize_t)n) {
    PyErr_SetString(
        PyExc_ValueError,
        "bpath_nx: nodes_list length is smaller than graph vertex count");
    return -1;
  }
  return 0;
}

// Helper: extract edge weight from NetworkX attr mapping given weight_key
// (or Py_None for unweighted default_w).
// Returns:
//   0 : valid finite non-negative weight written to *out_w
//   2 : edge is hidden (weight_key present with value None — matches NetworkX)
//   1 : negative or non-finite (NaN / Inf) weight
//  -1 : Python exception set
static int extract_edge_weight(PyObject *attr, PyObject *weight_key,
                               double default_w, double *out_w) {
  if (weight_key == Py_None) {
    *out_w = default_w;
    return 0;
  }

  PyObject *val = NULL;
  int owned = 0;

  if (PyDict_Check(attr)) {
    val = PyDict_GetItemWithError(attr, weight_key);
    if (val == NULL) {
      if (PyErr_Occurred()) {
        return -1;
      }
      *out_w = default_w;
      return 0;
    }
  } else if (PyMapping_Check(attr)) {
    val = PyObject_GetItem(attr, weight_key);
    if (val == NULL) {
      if (PyErr_ExceptionMatches(PyExc_KeyError)) {
        PyErr_Clear();
        *out_w = default_w;
        return 0;
      }
      return -1;
    }
    owned = 1;
  } else {
    *out_w = default_w;
    return 0;
  }

  if (val == Py_None) {
    if (owned) {
      Py_DECREF(val);
    }
    return 2; // hidden edge
  }

  double w = PyFloat_AsDouble(val);
  if (owned) {
    Py_DECREF(val);
  }
  if (w == -1.0 && PyErr_Occurred()) {
    return -1;
  }
  if (isnan(w) || isinf(w) || w < 0.0) {
    return 1;
  }
  if (w == 0.0) {
    w = 0.0; // canonicalize -0.0
  }
  *out_w = w;
  return 0;
}

// Append one validated arc (v_obj, attr) to dynamic edges array.
static int append_arc(PyObject *node_to_idx, PyObject *v_obj, PyObject *attr,
                      PyObject *weight_key, double default_w, node_t n,
                      Edge **edges_p, uint64_t *cap_p, uint64_t *cur_p,
                      double *sum_w_p) {
  double w = default_w;
  int wrc = extract_edge_weight(attr, weight_key, default_w, &w);
  if (wrc == 2) {
    return 0; // hidden edge (weight is None)
  }
  if (wrc != 0) {
    if (wrc > 0) {
      PyErr_SetString(
          PyExc_ValueError,
          "bpath_nx: contradictory negative or non-finite edge weight");
    }
    return -1;
  }

  PyObject *v_idx_obj = PyDict_GetItemWithError(node_to_idx, v_obj);
  if (!v_idx_obj) {
    if (!PyErr_Occurred()) {
      PyErr_SetString(PyExc_KeyError,
                      "bpath_nx: neighbor missing from node_to_idx");
    }
    return -1;
  }
  Py_ssize_t v_idx = PyLong_AsSsize_t(v_idx_obj);
  if (v_idx == -1 && PyErr_Occurred()) {
    return -1;
  }
  if (v_idx < 0 || (uint64_t)v_idx >= (uint64_t)n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: neighbor index out of range");
    return -1;
  }

  uint64_t cur = *cur_p;
  if (cur >= (uint64_t)(NODE_MAX - 1)) {
    PyErr_SetString(PyExc_OverflowError, "bpath_nx: arc count exceeds uint32");
    return -1;
  }
  if (cur >= *cap_p) {
    uint64_t new_cap = (*cap_p == 0) ? 64 : (*cap_p * 2);
    if (new_cap <= cur) {
      new_cap = cur + 1;
    }
    if (new_cap > (uint64_t)(NODE_MAX - 1)) {
      new_cap = (uint64_t)(NODE_MAX - 1);
    }
    Edge *tmp = (Edge *)realloc(*edges_p, (size_t)new_cap * sizeof(Edge));
    if (!tmp) {
      PyErr_NoMemory();
      return -1;
    }
    *edges_p = tmp;
    *cap_p = new_cap;
  }

  (*edges_p)[cur].v = (node_t)v_idx;
  (*edges_p)[cur].w = (weight_t)w;
  *cur_p = cur + 1;
  *sum_w_p += w;
  return 0;
}

// Class method: BpathCsr.from_nx_adj(adj_mapping, nodes_list, node_to_idx, weight_key, default_weight=1.0)
// Supports both fast plain-dict NetworkX graphs AND arbitrary Mapping views
// (SubGraph / FilterAdjacency / UnionAdjacency / ReverseView / etc.).
static PyObject *BpathCsr_from_nx_adj(PyTypeObject *type, PyObject *args) {
  PyObject *adj_map = NULL;
  PyObject *nodes_list = NULL;
  PyObject *node_to_idx = NULL;
  PyObject *weight_key = Py_None;
  double default_w = 1.0;

  if (!PyArg_ParseTuple(args, "OO!O!O|d", &adj_map, &PyList_Type, &nodes_list,
                        &PyDict_Type, &node_to_idx, &weight_key, &default_w)) {
    return NULL;
  }
  if (!PyMapping_Check(adj_map)) {
    PyErr_SetString(PyExc_TypeError,
                    "bpath_nx: adjacency object must be a mapping");
    return NULL;
  }
  if (isnan(default_w) || isinf(default_w) || default_w < 0.0) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_nx: default_weight must be finite and non-negative");
    return NULL;
  }

  Py_ssize_t n_py = PyList_GET_SIZE(nodes_list);
  if (n_py < 0 || (uint64_t)n_py >= (uint64_t)(NODE_MAX - 1)) {
    PyErr_SetString(PyExc_OverflowError, "bpath_nx: node count exceeds uint32");
    return NULL;
  }
  node_t n = (node_t)n_py;

  node_t *offset = (node_t *)calloc((size_t)n + 1, sizeof(node_t));
  if (!offset) {
    return PyErr_NoMemory();
  }

  const int adj_is_dict = PyDict_Check(adj_map);

  // Pass 1: estimate upper bound on arc count to pre-size edges[] once.
  uint64_t cap_m = 0;
  for (node_t u = 0; u < n; ++u) {
    PyObject *u_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)u);
    PyObject *nbrs = NULL;
    int nbrs_owned = 0;
    if (adj_is_dict) {
      nbrs = PyDict_GetItemWithError(adj_map, u_obj);
      if (!nbrs && PyErr_Occurred()) {
        free(offset);
        return NULL;
      }
    } else {
      nbrs = PyObject_GetItem(adj_map, u_obj);
      if (!nbrs) {
        if (PyErr_ExceptionMatches(PyExc_KeyError)) {
          PyErr_Clear();
          continue;
        }
        free(offset);
        return NULL;
      }
      nbrs_owned = 1;
    }

    if (nbrs) {
      Py_ssize_t deg = 0;
      if (PyDict_Check(nbrs)) {
        deg = PyDict_GET_SIZE(nbrs);
      } else if (PyMapping_Check(nbrs)) {
        deg = PyMapping_Size(nbrs);
        if (deg < 0) {
          if (nbrs_owned) {
            Py_DECREF(nbrs);
          }
          free(offset);
          return NULL;
        }
      }
      if (nbrs_owned) {
        Py_DECREF(nbrs);
      }
      if (deg > 0) {
        if ((uint64_t)deg >= (uint64_t)(NODE_MAX - 1) ||
            cap_m > (uint64_t)(NODE_MAX - 1) - (uint64_t)deg) {
          free(offset);
          PyErr_SetString(PyExc_OverflowError,
                          "bpath_nx: arc count exceeds uint32");
          return NULL;
        }
        cap_m += (uint64_t)deg;
      }
    }
  }

  Edge *edges = NULL;
  if (cap_m > 0) {
    edges = (Edge *)malloc((size_t)cap_m * sizeof(Edge));
    if (!edges) {
      free(offset);
      return PyErr_NoMemory();
    }
  }

  // Pass 2: scatter non-hidden edges and extract weights.
  uint64_t cur = 0;
  double sum_w = 0.0;
  offset[0] = 0;

  for (node_t u = 0; u < n; ++u) {
    PyObject *u_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)u);
    PyObject *nbrs = NULL;
    int nbrs_owned = 0;
    if (adj_is_dict) {
      nbrs = PyDict_GetItemWithError(adj_map, u_obj);
      if (!nbrs && PyErr_Occurred()) {
        free(edges);
        free(offset);
        return NULL;
      }
    } else {
      nbrs = PyObject_GetItem(adj_map, u_obj);
      if (!nbrs) {
        if (PyErr_ExceptionMatches(PyExc_KeyError)) {
          PyErr_Clear();
          offset[u + 1] = (node_t)cur;
          continue;
        }
        free(edges);
        free(offset);
        return NULL;
      }
      nbrs_owned = 1;
    }

    if (nbrs && PyDict_Check(nbrs)) {
      Py_ssize_t pos = 0;
      PyObject *v_obj = NULL;
      PyObject *attr = NULL;
      while (PyDict_Next(nbrs, &pos, &v_obj, &attr)) {
        if (append_arc(node_to_idx, v_obj, attr, weight_key, default_w, n,
                       &edges, &cap_m, &cur, &sum_w) < 0) {
          if (nbrs_owned) {
            Py_DECREF(nbrs);
          }
          free(edges);
          free(offset);
          return NULL;
        }
      }
    } else if (nbrs && PyMapping_Check(nbrs)) {
      PyObject *items = PyMapping_Items(nbrs);
      if (!items) {
        if (nbrs_owned) {
          Py_DECREF(nbrs);
        }
        free(edges);
        free(offset);
        return NULL;
      }
      PyObject *fast_items =
          PySequence_Fast(items, "bpath_nx: adjacency items must be iterable");
      Py_DECREF(items);
      if (!fast_items) {
        if (nbrs_owned) {
          Py_DECREF(nbrs);
        }
        free(edges);
        free(offset);
        return NULL;
      }
      Py_ssize_t ilen = PySequence_Fast_GET_SIZE(fast_items);
      PyObject **iarr = PySequence_Fast_ITEMS(fast_items);
      for (Py_ssize_t j = 0; j < ilen; ++j) {
        PyObject *pair = iarr[j];
        if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) != 2) {
          Py_DECREF(fast_items);
          if (nbrs_owned) {
            Py_DECREF(nbrs);
          }
          free(edges);
          free(offset);
          PyErr_SetString(PyExc_TypeError,
                          "bpath_nx: adjacency items() must yield (node, attr) pairs");
          return NULL;
        }
        PyObject *v_obj = PyTuple_GET_ITEM(pair, 0);
        PyObject *attr = PyTuple_GET_ITEM(pair, 1);
        if (append_arc(node_to_idx, v_obj, attr, weight_key, default_w, n,
                       &edges, &cap_m, &cur, &sum_w) < 0) {
          Py_DECREF(fast_items);
          if (nbrs_owned) {
            Py_DECREF(nbrs);
          }
          free(edges);
          free(offset);
          return NULL;
        }
      }
      Py_DECREF(fast_items);
    }

    if (nbrs_owned) {
      Py_DECREF(nbrs);
    }
    offset[u + 1] = (node_t)cur;
  }

  node_t m = (node_t)cur;
  if (m == 0 && edges != NULL) {
    free(edges);
    edges = NULL;
  }

  double mean_w = 0.0;
  if (m > 0) {
    if (isfinite(sum_w)) {
      mean_w = sum_w / (double)m;
    } else {
      double inv_m = 1.0 / (double)m;
      for (node_t i = 0; i < m; ++i) {
        mean_w += (double)edges[i].w * inv_m;
      }
      if (!isfinite(mean_w)) {
        mean_w = 0.0;
      }
    }
  }

  BpathCsrObject *self = (BpathCsrObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(edges);
    free(offset);
    return NULL;
  }

  self->g.n = n;
  self->g.m = m;
  self->g.offset = offset;
  self->g.edges = edges;
  self->g.mean_weight = (weight_t)mean_w;
  self->lock = PyThread_allocate_lock();
  self->ws = bpath_workspace_create();
  self->buf =
      (n > 0) ? (bpath_entry *)malloc((size_t)n * sizeof(bpath_entry)) : NULL;

  if (!self->lock || !self->ws || (n > 0 && !self->buf)) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

// Parse a Python sequence of integer vertex indices into a malloc'd node_t array.
static int parse_node_seq(PyObject *seq_obj, node_t n, node_t **out_arr,
                          node_t *out_len) {
  *out_arr = NULL;
  *out_len = 0;
  if (seq_obj == Py_None) {
    return 0;
  }
  PyObject *fast = PySequence_Fast(
      seq_obj, "bpath_nx: expected sequence of int node indices");
  if (!fast) {
    return -1;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  if (len == 0) {
    Py_DECREF(fast);
    return 0;
  }
  if ((uint64_t)len >= (uint64_t)(NODE_MAX - 1)) {
    Py_DECREF(fast);
    PyErr_SetString(PyExc_OverflowError, "bpath_nx: sequence length exceeds uint32");
    return -1;
  }
  node_t *arr = (node_t *)malloc((size_t)len * sizeof(node_t));
  if (!arr) {
    Py_DECREF(fast);
    PyErr_NoMemory();
    return -1;
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    Py_ssize_t v = PyLong_AsSsize_t(items[i]);
    if (v == -1 && PyErr_Occurred()) {
      free(arr);
      Py_DECREF(fast);
      return -1;
    }
    if (v < 0 || (uint64_t)v >= (uint64_t)n) {
      free(arr);
      Py_DECREF(fast);
      PyErr_SetString(PyExc_ValueError, "bpath_nx: vertex index out of range");
      return -1;
    }
    arr[i] = (node_t)v;
  }
  Py_DECREF(fast);
  *out_arr = arr;
  *out_len = (node_t)len;
  return 0;
}

// Build Python dict[Node, float] directly from settled buffer.
static PyObject *build_lengths_dict(PyObject *nodes_list,
                                    const bpath_entry *buf, node_t n_settled) {
  PyObject *d = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!d) {
    return NULL;
  }
  for (node_t i = 0; i < n_settled; ++i) {
    PyObject *key = PyList_GET_ITEM(nodes_list, (Py_ssize_t)buf[i].v);
    PyObject *val = PyFloat_FromDouble((double)buf[i].d);
    if (!val || PyDict_SetItem(d, key, val) < 0) {
      Py_XDECREF(val);
      Py_DECREF(d);
      return NULL;
    }
    Py_DECREF(val);
  }
  return d;
}

// Build Python dict[Node, list[Node]] for all settled vertices in one forward pass:
// Since settled[0..n_settled) is in topological predecessor order (every pr was
// settled strictly before its child), paths[v] = paths[pr] + [v].
static PyObject *build_paths_dict(PyObject *nodes_list, const bpath_entry *buf,
                                  node_t n_settled, node_t n) {
  PyObject *paths = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!paths) {
    return NULL;
  }
  PyObject **path_by_node = (PyObject **)calloc((size_t)n, sizeof(PyObject *));
  if (!path_by_node) {
    Py_DECREF(paths);
    return PyErr_NoMemory();
  }

  for (node_t i = 0; i < n_settled; ++i) {
    node_t v = buf[i].v;
    node_t pr = buf[i].pr;
    PyObject *v_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)v);
    PyObject *plist = NULL;

    if (pr == NODE_MAX || pr == v || path_by_node[pr] == NULL) {
      plist = PyList_New(1);
      if (!plist) {
        goto fail;
      }
      Py_INCREF(v_obj);
      PyList_SET_ITEM(plist, 0, v_obj);
    } else {
      PyObject *parent = path_by_node[pr];
      Py_ssize_t plen = PyList_GET_SIZE(parent);
      plist = PyList_New(plen + 1);
      if (!plist) {
        goto fail;
      }
      for (Py_ssize_t k = 0; k < plen; ++k) {
        PyObject *item = PyList_GET_ITEM(parent, k);
        Py_INCREF(item);
        PyList_SET_ITEM(plist, k, item);
      }
      Py_INCREF(v_obj);
      PyList_SET_ITEM(plist, plen, v_obj);
    }

    if (PyDict_SetItem(paths, v_obj, plist) < 0) {
      Py_DECREF(plist);
      goto fail;
    }
    path_by_node[v] = plist; // borrowed from `paths` dict
    Py_DECREF(plist);
  }

  free(path_by_node);
  return paths;

fail:
  free(path_by_node);
  Py_DECREF(paths);
  return NULL;
}

// Build zero-distance results for seeds when cutoff < 0.0 (matches NetworkX
// _dijkstra_multisource semantics where seeds are settled at distance 0).
static PyObject *build_seeds_only_result(PyObject *nodes_list,
                                         const node_t *seeds, node_t n_seeds,
                                         int return_paths) {
  PyObject *lengths = _PyDict_NewPresized((Py_ssize_t)n_seeds);
  if (!lengths) {
    return NULL;
  }
  PyObject *paths =
      return_paths ? _PyDict_NewPresized((Py_ssize_t)n_seeds) : NULL;
  if (return_paths && !paths) {
    Py_DECREF(lengths);
    return NULL;
  }

  for (node_t i = 0; i < n_seeds; ++i) {
    PyObject *s_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)seeds[i]);
    PyObject *zero = PyFloat_FromDouble(0.0);
    if (!zero || PyDict_SetItem(lengths, s_obj, zero) < 0) {
      Py_XDECREF(zero);
      Py_DECREF(lengths);
      Py_XDECREF(paths);
      return NULL;
    }
    Py_DECREF(zero);
    if (return_paths) {
      PyObject *plist = PyList_New(1);
      if (!plist) {
        Py_DECREF(lengths);
        Py_DECREF(paths);
        return NULL;
      }
      Py_INCREF(s_obj);
      PyList_SET_ITEM(plist, 0, s_obj);
      if (PyDict_SetItem(paths, s_obj, plist) < 0) {
        Py_DECREF(plist);
        Py_DECREF(lengths);
        Py_DECREF(paths);
        return NULL;
      }
      Py_DECREF(plist);
    }
  }

  if (!return_paths) {
    return lengths;
  }
  return Py_BuildValue("(NN)", lengths, paths);
}

// csr.solve(nodes_list, seeds_seq, cutoff=None, targets_seq=None, stop_any=False,
//           stop_all=False, return_paths=False)
static PyObject *BpathCsr_solve(BpathCsrObject *self, PyObject *args) {
  PyObject *nodes_list = NULL;
  PyObject *seeds_obj = NULL;
  PyObject *cutoff_obj = Py_None;
  PyObject *targets_obj = Py_None;
  int stop_any = 0;
  int stop_all = 0;
  int return_paths = 0;

  if (!PyArg_ParseTuple(args, "O!O|OOppp", &PyList_Type, &nodes_list,
                        &seeds_obj, &cutoff_obj, &targets_obj, &stop_any,
                        &stop_all, &return_paths)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }

  double cutoff = (double)BPATH_UNBOUNDED;
  int negative_cutoff = 0;
  if (cutoff_obj != Py_None) {
    cutoff = PyFloat_AsDouble(cutoff_obj);
    if (cutoff == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(cutoff)) {
      PyErr_SetString(PyExc_ValueError, "bpath_nx: cutoff must not be NaN");
      return NULL;
    }
    if (cutoff < 0.0) {
      negative_cutoff = 1;
    }
  }

  node_t *seeds = NULL;
  node_t n_seeds = 0;
  if (parse_node_seq(seeds_obj, self->g.n, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds == 0) {
    free(seeds);
    PyObject *empty_d = PyDict_New();
    if (!empty_d) {
      return NULL;
    }
    if (!return_paths) {
      return empty_d;
    }
    PyObject *empty_p = PyDict_New();
    if (!empty_p) {
      Py_DECREF(empty_d);
      return NULL;
    }
    return Py_BuildValue("(NN)", empty_d, empty_p);
  }

  if (negative_cutoff) {
    PyObject *ret =
        build_seeds_only_result(nodes_list, seeds, n_seeds, return_paths);
    free(seeds);
    return ret;
  }

  node_t *targets = NULL;
  node_t n_targets = 0;
  if (parse_node_seq(targets_obj, self->g.n, &targets, &n_targets) < 0) {
    free(seeds);
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf) < 0) {
    free(seeds);
    free(targets);
    return NULL;
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget = isinf(cutoff) ? BPATH_UNBOUNDED : (weight_t)cutoff;
  opts.targets = targets;
  opts.len_targets = n_targets;
  opts.flags = BPATH_BOUND_INCLUSIVE;
  if (n_targets > 0) {
    if (stop_any) {
      opts.flags |= BPATH_STOP_ANY_TARGET;
    } else if (stop_all) {
      opts.flags |= BPATH_STOP_ALL_TARGETS;
    }
  }

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(ws, &self->g, seeds, NULL, n_seeds, &opts, buf,
                             self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  free(targets);

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf);
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }

  PyObject *lengths = build_lengths_dict(nodes_list, buf, n_settled);
  if (!lengths) {
    csr_release_scratch(self, ws, buf);
    return NULL;
  }
  if (!return_paths) {
    csr_release_scratch(self, ws, buf);
    return lengths;
  }
  PyObject *paths = build_paths_dict(nodes_list, buf, n_settled, self->g.n);
  csr_release_scratch(self, ws, buf);
  if (!paths) {
    Py_DECREF(lengths);
    return NULL;
  }
  return Py_BuildValue("(NN)", lengths, paths);
}

// Shared helper for single- or multi-source shortest path to a single target
// with optional cutoff (no intermediate Python dicts built).
static PyObject *run_target_p2p(BpathCsrObject *self, PyObject *nodes_list,
                                const node_t *seeds, node_t n_seeds,
                                node_t tgt, double cutoff,
                                int negative_cutoff) {
  for (node_t i = 0; i < n_seeds; ++i) {
    if (seeds[i] == tgt) {
      PyObject *plist = PyList_New(1);
      if (!plist) {
        return NULL;
      }
      PyObject *u = PyList_GET_ITEM(nodes_list, (Py_ssize_t)tgt);
      Py_INCREF(u);
      PyList_SET_ITEM(plist, 0, u);
      return Py_BuildValue("(dN)", 0.0, plist);
    }
  }
  if (negative_cutoff || n_seeds == 0) {
    Py_RETURN_NONE;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf) < 0) {
    return NULL;
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget = isinf(cutoff) ? BPATH_UNBOUNDED : (weight_t)cutoff;
  opts.targets = &tgt;
  opts.len_targets = 1;
  opts.flags = BPATH_BOUND_INCLUSIVE | BPATH_STOP_ANY_TARGET;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(ws, &self->g, seeds, NULL, n_seeds, &opts, buf,
                             self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf);
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }
  if (n_settled == 0 || buf[n_settled - 1].v != tgt) {
    csr_release_scratch(self, ws, buf);
    Py_RETURN_NONE;
  }

  double total_cost = (double)buf[n_settled - 1].d;
  size_t cap = 64;
  size_t len = 0;
  node_t *chain = (node_t *)malloc(cap * sizeof(node_t));
  if (!chain) {
    csr_release_scratch(self, ws, buf);
    return PyErr_NoMemory();
  }
  node_t cur = tgt;
  for (Py_ssize_t i = (Py_ssize_t)n_settled - 1; i >= 0; --i) {
    if (buf[i].v == cur) {
      if (len == cap) {
        cap *= 2;
        node_t *tmp = (node_t *)realloc(chain, cap * sizeof(node_t));
        if (!tmp) {
          free(chain);
          csr_release_scratch(self, ws, buf);
          return PyErr_NoMemory();
        }
        chain = tmp;
      }
      chain[len++] = cur;
      if (buf[i].pr == NODE_MAX || buf[i].pr == cur) {
        break;
      }
      cur = buf[i].pr;
    }
  }
  csr_release_scratch(self, ws, buf);

  PyObject *plist = PyList_New((Py_ssize_t)len);
  if (!plist) {
    free(chain);
    return NULL;
  }
  for (size_t k = 0; k < len; ++k) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)chain[len - 1 - k]);
    Py_INCREF(obj);
    PyList_SET_ITEM(plist, (Py_ssize_t)k, obj);
  }
  free(chain);
  return Py_BuildValue("(dN)", total_cost, plist);
}

// csr.shortest_path_p2p(nodes_list, src_idx, tgt_idx, cutoff=None) -> (total_cost, path_list) or None
static PyObject *BpathCsr_shortest_path_p2p(BpathCsrObject *self,
                                            PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  PyObject *cutoff_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O!nn|O", &PyList_Type, &nodes_list, &src_py,
                        &tgt_py, &cutoff_obj)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }
  if (src_py < 0 || tgt_py < 0 || (uint64_t)src_py >= (uint64_t)self->g.n ||
      (uint64_t)tgt_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source or target out of range");
    return NULL;
  }

  double cutoff = (double)BPATH_UNBOUNDED;
  int negative_cutoff = 0;
  if (cutoff_obj != Py_None) {
    cutoff = PyFloat_AsDouble(cutoff_obj);
    if (cutoff == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(cutoff)) {
      PyErr_SetString(PyExc_ValueError, "bpath_nx: cutoff must not be NaN");
      return NULL;
    }
    if (cutoff < 0.0) {
      negative_cutoff = 1;
    }
  }

  node_t src = (node_t)src_py;
  node_t tgt = (node_t)tgt_py;
  return run_target_p2p(self, nodes_list, &src, 1, tgt, cutoff,
                        negative_cutoff);
}

// csr.shortest_path_multi_p2p(nodes_list, seeds_seq, tgt_idx, cutoff=None) -> (total_cost, path_list) or None
static PyObject *BpathCsr_shortest_path_multi_p2p(BpathCsrObject *self,
                                                  PyObject *args) {
  PyObject *nodes_list = NULL;
  PyObject *seeds_obj = NULL;
  Py_ssize_t tgt_py = 0;
  PyObject *cutoff_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O!On|O", &PyList_Type, &nodes_list, &seeds_obj,
                        &tgt_py, &cutoff_obj)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }
  if (tgt_py < 0 || (uint64_t)tgt_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: target out of range");
    return NULL;
  }

  double cutoff = (double)BPATH_UNBOUNDED;
  int negative_cutoff = 0;
  if (cutoff_obj != Py_None) {
    cutoff = PyFloat_AsDouble(cutoff_obj);
    if (cutoff == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(cutoff)) {
      PyErr_SetString(PyExc_ValueError, "bpath_nx: cutoff must not be NaN");
      return NULL;
    }
    if (cutoff < 0.0) {
      negative_cutoff = 1;
    }
  }

  node_t *seeds = NULL;
  node_t n_seeds = 0;
  if (parse_node_seq(seeds_obj, self->g.n, &seeds, &n_seeds) < 0) {
    return NULL;
  }

  PyObject *ret = run_target_p2p(self, nodes_list, seeds, n_seeds,
                                 (node_t)tgt_py, cutoff, negative_cutoff);
  free(seeds);
  return ret;
}

// csr.ego_nodes(nodes_list, center_idx, radius) -> list[Node]
static PyObject *BpathCsr_ego_nodes(BpathCsrObject *self, PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t center_py = 0;
  double radius = 0.0;
  if (!PyArg_ParseTuple(args, "O!nd", &PyList_Type, &nodes_list, &center_py,
                        &radius)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }
  if (center_py < 0 || (uint64_t)center_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: center out of range");
    return NULL;
  }
  if (isnan(radius)) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: radius must not be NaN");
    return NULL;
  }
  // Matches NetworkX ego_graph: center is always at distance 0 even when radius < 0.
  if (radius < 0.0) {
    PyObject *out = PyList_New(1);
    if (!out) {
      return NULL;
    }
    PyObject *obj = PyList_GET_ITEM(nodes_list, center_py);
    Py_INCREF(obj);
    PyList_SET_ITEM(out, 0, obj);
    return out;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf) < 0) {
    return NULL;
  }

  node_t center = (node_t)center_py;
  bpath_opts opts = bpath_opts_default();
  opts.budget = isinf(radius) ? BPATH_UNBOUNDED : (weight_t)radius;
  opts.flags = BPATH_BOUND_INCLUSIVE;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(ws, &self->g, &center, NULL, 1, &opts, buf,
                             self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf);
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }

  PyObject *out = PyList_New((Py_ssize_t)n_settled);
  if (!out) {
    csr_release_scratch(self, ws, buf);
    return NULL;
  }
  for (node_t i = 0; i < n_settled; ++i) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)buf[i].v);
    Py_INCREF(obj);
    PyList_SET_ITEM(out, (Py_ssize_t)i, obj);
  }
  csr_release_scratch(self, ws, buf);
  return out;
}

// csr.voronoi(nodes_list, seeds_seq, max_cost=None) -> (nearest_seed_dict, dist_dict)
static PyObject *BpathCsr_voronoi(BpathCsrObject *self, PyObject *args) {
  PyObject *nodes_list = NULL;
  PyObject *seeds_obj = NULL;
  PyObject *cutoff_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O!O|O", &PyList_Type, &nodes_list, &seeds_obj,
                        &cutoff_obj)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }

  double cutoff = (double)BPATH_UNBOUNDED;
  if (cutoff_obj != Py_None) {
    cutoff = PyFloat_AsDouble(cutoff_obj);
    if (cutoff == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(cutoff) || cutoff < 0.0) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_nx: max_cost must be non-negative (or None)");
      return NULL;
    }
  }

  node_t *seeds = NULL;
  node_t n_seeds = 0;
  if (parse_node_seq(seeds_obj, self->g.n, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds == 0) {
    free(seeds);
    PyObject *empty_n = PyDict_New();
    if (!empty_n) {
      return NULL;
    }
    PyObject *empty_d = PyDict_New();
    if (!empty_d) {
      Py_DECREF(empty_n);
      return NULL;
    }
    return Py_BuildValue("(NN)", empty_n, empty_d);
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf) < 0) {
    free(seeds);
    return NULL;
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget = isinf(cutoff) ? BPATH_UNBOUNDED : (weight_t)cutoff;
  opts.flags = BPATH_BOUND_INCLUSIVE;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(ws, &self->g, seeds, NULL, n_seeds, &opts, buf,
                             self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf);
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }

  PyObject *nearest = _PyDict_NewPresized((Py_ssize_t)n_settled);
  PyObject *dists = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!nearest || !dists) {
    Py_XDECREF(nearest);
    Py_XDECREF(dists);
    csr_release_scratch(self, ws, buf);
    return NULL;
  }
  for (node_t i = 0; i < n_settled; ++i) {
    PyObject *v_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)buf[i].v);
    node_t r = buf[i].root < self->g.n ? buf[i].root : buf[i].v;
    PyObject *r_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)r);
    PyObject *d_obj = PyFloat_FromDouble((double)buf[i].d);
    if (!d_obj || PyDict_SetItem(nearest, v_obj, r_obj) < 0 ||
        PyDict_SetItem(dists, v_obj, d_obj) < 0) {
      Py_XDECREF(d_obj);
      Py_DECREF(nearest);
      Py_DECREF(dists);
      csr_release_scratch(self, ws, buf);
      return NULL;
    }
    Py_DECREF(d_obj);
  }
  csr_release_scratch(self, ws, buf);
  return Py_BuildValue("(NN)", nearest, dists);
}

static PyObject *BpathCsr_num_nodes(BpathCsrObject *self,
                                    PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.n);
}

static PyObject *BpathCsr_num_arcs(BpathCsrObject *self,
                                   PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.m);
}

static PyMethodDef BpathCsr_methods[] = {
    {"from_nx_adj", (PyCFunction)BpathCsr_from_nx_adj,
     METH_VARARGS | METH_CLASS,
     "Build a CSR graph directly from NetworkX G._adj (dict or Mapping view)."},
    {"solve", (PyCFunction)BpathCsr_solve, METH_VARARGS,
     "Run bounded multi-source bpath_query_sparse_ws (GIL released) returning dicts."},
    {"shortest_path_p2p", (PyCFunction)BpathCsr_shortest_path_p2p, METH_VARARGS,
     "Run exact point-to-point shortest path with BPATH_STOP_ANY_TARGET (GIL released)."},
    {"shortest_path_multi_p2p", (PyCFunction)BpathCsr_shortest_path_multi_p2p,
     METH_VARARGS,
     "Run exact multi-source shortest path to a target with BPATH_STOP_ANY_TARGET."},
    {"ego_nodes", (PyCFunction)BpathCsr_ego_nodes, METH_VARARGS,
     "Return all nodes within distance radius using sublinear bpath_query_sparse_ws."},
    {"voronoi", (PyCFunction)BpathCsr_voronoi, METH_VARARGS,
     "Single-pass multi-source Voronoi catchment partitioning."},
    {"num_nodes", (PyCFunction)BpathCsr_num_nodes, METH_NOARGS,
     "Return vertex count."},
    {"num_arcs", (PyCFunction)BpathCsr_num_arcs, METH_NOARGS,
     "Return directed arc count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathCsrType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathCsr",
    .tp_basicsize = sizeof(BpathCsrObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathCsr_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Opaque C99 bpath CSR graph + thread-safe reusable workspace.",
    .tp_methods = BpathCsr_methods,
};

static PyModuleDef bpath_ext_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_bpath_ext",
    .m_doc = "C99 CPython extension wrapping bpath (Dial2 + IEEE-754 Radix Heap).",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit__bpath_ext(void) {
  if (PyType_Ready(&BpathCsrType) < 0) {
    return NULL;
  }
  PyObject *m = PyModule_Create(&bpath_ext_module);
  if (!m) {
    return NULL;
  }
  Py_INCREF(&BpathCsrType);
  if (PyModule_AddObject(m, "BpathCsr", (PyObject *)&BpathCsrType) < 0) {
    Py_DECREF(&BpathCsrType);
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
