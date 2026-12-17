#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "bpath.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  PyObject_HEAD
  bpath_graph g;
  bpath_workspace *ws;
  bpath_entry *buf;
  uint8_t has_negative;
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
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// Helper: extract edge weight from NetworkX attr_dict given weight_key (or None for unweighted 1.0).
// Returns 0 on success, -1 on Python exception, 1 if negative/invalid weight detected.
static int extract_edge_weight(PyObject *attr_dict, PyObject *weight_key,
                               double default_w, double *out_w) {
  if (weight_key == Py_None) {
    *out_w = default_w;
    return 0;
  }
  if (!PyDict_Check(attr_dict)) {
    *out_w = default_w;
    return 0;
  }
  PyObject *val = PyDict_GetItem(attr_dict, weight_key);
  if (val == NULL || val == Py_None) {
    *out_w = default_w;
    return 0;
  }
  double w = PyFloat_AsDouble(val);
  if (w == -1.0 && PyErr_Occurred()) {
    return -1;
  }
  if (isnan(w) || isinf(w) || w < 0.0) {
    return 1;
  }
  *out_w = w;
  return 0;
}

// Class method: BpathCsr.from_nx_adj(adj_dict, nodes_list, node_to_idx, weight_key, default_weight=1.0)
static PyObject *BpathCsr_from_nx_adj(PyTypeObject *type, PyObject *args) {
  PyObject *adj_dict = NULL;
  PyObject *nodes_list = NULL;
  PyObject *node_to_idx = NULL;
  PyObject *weight_key = Py_None;
  double default_w = 1.0;

  if (!PyArg_ParseTuple(args, "O!O!O!O|d", &PyDict_Type, &adj_dict,
                        &PyList_Type, &nodes_list, &PyDict_Type, &node_to_idx,
                        &weight_key, &default_w)) {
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

  // Pass 1: count out-degrees directly from NetworkX _adj dict.
  uint64_t total_m = 0;
  for (node_t u = 0; u < n; ++u) {
    PyObject *u_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)u);
    PyObject *nbrs = PyDict_GetItem(adj_dict, u_obj);
    if (nbrs && PyDict_Check(nbrs)) {
      Py_ssize_t deg = PyDict_GET_SIZE(nbrs);
      if (deg > 0) {
        total_m += (uint64_t)deg;
        offset[u + 1] = (node_t)deg;
      }
    }
  }

  if (total_m >= (uint64_t)(NODE_MAX - 1)) {
    free(offset);
    PyErr_SetString(PyExc_OverflowError, "bpath_nx: arc count exceeds uint32");
    return NULL;
  }
  for (node_t u = 0; u < n; ++u) {
    offset[u + 1] += offset[u];
  }
  node_t m = (node_t)total_m;

  Edge *edges = NULL;
  if (m > 0) {
    edges = (Edge *)malloc((size_t)m * sizeof(Edge));
    if (!edges) {
      free(offset);
      return PyErr_NoMemory();
    }
  }

  // Pass 2: scatter edges and extract weights.
  double sum_w = 0.0;
  for (node_t u = 0; u < n; ++u) {
    PyObject *u_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)u);
    PyObject *nbrs = PyDict_GetItem(adj_dict, u_obj);
    if (!nbrs || !PyDict_Check(nbrs)) {
      continue;
    }
    Py_ssize_t pos = 0;
    PyObject *v_obj = NULL;
    PyObject *attr = NULL;
    node_t cur = offset[u];
    while (PyDict_Next(nbrs, &pos, &v_obj, &attr)) {
      PyObject *v_idx_obj = PyDict_GetItem(node_to_idx, v_obj);
      if (!v_idx_obj) {
        free(edges);
        free(offset);
        PyErr_SetString(PyExc_KeyError, "bpath_nx: neighbor missing from node_to_idx");
        return NULL;
      }
      long v_idx = PyLong_AsLong(v_idx_obj);
      if (v_idx < 0 || (node_t)v_idx >= n) {
        free(edges);
        free(offset);
        if (!PyErr_Occurred()) {
          PyErr_SetString(PyExc_ValueError, "bpath_nx: neighbor index out of range");
        }
        return NULL;
      }
      double w = default_w;
      int wrc = extract_edge_weight(attr, weight_key, default_w, &w);
      if (wrc != 0) {
        free(edges);
        free(offset);
        if (wrc > 0) {
          PyErr_SetString(
              PyExc_ValueError,
              "bpath_nx: contradictory negative or non-finite edge weight");
        }
        return NULL;
      }
      edges[cur].v = (node_t)v_idx;
      edges[cur].w = (weight_t)w;
      cur++;
      sum_w += w;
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
  self->g.mean_weight = (m > 0) ? (weight_t)(sum_w / (double)m) : 0.0;
  self->ws = bpath_workspace_create();
  self->buf = (n > 0) ? (bpath_entry *)malloc((size_t)n * sizeof(bpath_entry)) : NULL;
  self->has_negative = 0;

  if (!self->ws || (n > 0 && !self->buf)) {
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
  PyObject *fast = PySequence_Fast(seq_obj, "bpath_nx: expected sequence of int node indices");
  if (!fast) {
    return -1;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  if (len == 0) {
    Py_DECREF(fast);
    return 0;
  }
  node_t *arr = (node_t *)malloc((size_t)len * sizeof(node_t));
  if (!arr) {
    Py_DECREF(fast);
    PyErr_NoMemory();
    return -1;
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    long v = PyLong_AsLong(items[i]);
    if (v < 0 || (node_t)v >= n) {
      free(arr);
      Py_DECREF(fast);
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError, "bpath_nx: vertex index out of range");
      }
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
static PyObject *build_lengths_dict(PyObject *nodes_list, const bpath_entry *buf,
                                    node_t n_settled) {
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
// settled strictly before its child), paths[v] = paths[pr] + [v]!
static PyObject *build_paths_dict(PyObject *nodes_list, const bpath_entry *buf,
                                  node_t n_settled, node_t n) {
  PyObject *paths = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!paths) {
    return NULL;
  }
  // Keep borrowed references to created path lists indexed by node_t for O(1) lookup.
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

  if (!PyArg_ParseTuple(args, "O!O|OOppp", &PyList_Type, &nodes_list, &seeds_obj,
                        &cutoff_obj, &targets_obj, &stop_any, &stop_all,
                        &return_paths)) {
    return NULL;
  }

  double cutoff = (double)BPATH_UNBOUNDED;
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
      PyObject *empty_d = PyDict_New();
      if (!return_paths) {
        return empty_d;
      }
      PyObject *empty_p = PyDict_New();
      return Py_BuildValue("(NN)", empty_d, empty_p);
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
    if (!return_paths) {
      return empty_d;
    }
    PyObject *empty_p = PyDict_New();
    return Py_BuildValue("(NN)", empty_d, empty_p);
  }

  node_t *targets = NULL;
  node_t n_targets = 0;
  if (parse_node_seq(targets_obj, self->g.n, &targets, &n_targets) < 0) {
    free(seeds);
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
  st = bpath_query_sparse_ws(self->ws, &self->g, seeds, NULL, n_seeds, &opts,
                             self->buf, self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  free(targets);

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }

  PyObject *lengths = build_lengths_dict(nodes_list, self->buf, n_settled);
  if (!lengths) {
    return NULL;
  }
  if (!return_paths) {
    return lengths;
  }
  PyObject *paths =
      build_paths_dict(nodes_list, self->buf, n_settled, self->g.n);
  if (!paths) {
    Py_DECREF(lengths);
    return NULL;
  }
  return Py_BuildValue("(NN)", lengths, paths);
}

// csr.shortest_path_p2p(nodes_list, src_idx, tgt_idx) -> (total_cost, path_list) or None
static PyObject *BpathCsr_shortest_path_p2p(BpathCsrObject *self,
                                            PyObject *args) {
  PyObject *nodes_list = NULL;
  unsigned long src_ul = 0, tgt_ul = 0;
  if (!PyArg_ParseTuple(args, "O!kk", &PyList_Type, &nodes_list, &src_ul,
                        &tgt_ul)) {
    return NULL;
  }
  if (src_ul >= self->g.n || tgt_ul >= self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source or target out of range");
    return NULL;
  }
  node_t src = (node_t)src_ul;
  node_t tgt = (node_t)tgt_ul;

  if (src == tgt) {
    PyObject *plist = PyList_New(1);
    if (!plist) {
      return NULL;
    }
    PyObject *u = PyList_GET_ITEM(nodes_list, (Py_ssize_t)src);
    Py_INCREF(u);
    PyList_SET_ITEM(plist, 0, u);
    return Py_BuildValue("(dN)", 0.0, plist);
  }

  bpath_opts opts = bpath_opts_default();
  opts.targets = &tgt;
  opts.len_targets = 1;
  opts.flags = BPATH_BOUND_INCLUSIVE | BPATH_STOP_ANY_TARGET;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(self->ws, &self->g, &src, NULL, 1, &opts,
                             self->buf, self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }
  if (n_settled == 0 || self->buf[n_settled - 1].v != tgt) {
    Py_RETURN_NONE;
  }

  double total_cost = (double)self->buf[n_settled - 1].d;
  // Walk backwards in one cache-sequential pass (predecessor strictly precedes child).
  size_t cap = 64;
  size_t len = 0;
  node_t *chain = (node_t *)malloc(cap * sizeof(node_t));
  if (!chain) {
    return PyErr_NoMemory();
  }
  node_t cur = tgt;
  for (Py_ssize_t i = (Py_ssize_t)n_settled - 1; i >= 0; --i) {
    if (self->buf[i].v == cur) {
      if (len == cap) {
        cap *= 2;
        node_t *tmp = (node_t *)realloc(chain, cap * sizeof(node_t));
        if (!tmp) {
          free(chain);
          return PyErr_NoMemory();
        }
        chain = tmp;
      }
      chain[len++] = cur;
      if (cur == src || self->buf[i].pr == NODE_MAX) {
        break;
      }
      cur = self->buf[i].pr;
    }
  }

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

// csr.ego_nodes(nodes_list, center_idx, radius) -> list[Node]
static PyObject *BpathCsr_ego_nodes(BpathCsrObject *self, PyObject *args) {
  PyObject *nodes_list = NULL;
  unsigned long center_ul = 0;
  double radius = 0.0;
  if (!PyArg_ParseTuple(args, "O!kd", &PyList_Type, &nodes_list, &center_ul,
                        &radius)) {
    return NULL;
  }
  if (center_ul >= self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: center out of range");
    return NULL;
  }
  if (isnan(radius)) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: radius must not be NaN");
    return NULL;
  }
  if (radius < 0.0) {
    return PyList_New(0);
  }

  node_t center = (node_t)center_ul;
  bpath_opts opts = bpath_opts_default();
  opts.budget = isinf(radius) ? BPATH_UNBOUNDED : (weight_t)radius;
  opts.flags = BPATH_BOUND_INCLUSIVE;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(self->ws, &self->g, &center, NULL, 1, &opts,
                             self->buf, self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }

  PyObject *out = PyList_New((Py_ssize_t)n_settled);
  if (!out) {
    return NULL;
  }
  for (node_t i = 0; i < n_settled; ++i) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)self->buf[i].v);
    Py_INCREF(obj);
    PyList_SET_ITEM(out, (Py_ssize_t)i, obj);
  }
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
    return Py_BuildValue("(NN)", PyDict_New(), PyDict_New());
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget = isinf(cutoff) ? BPATH_UNBOUNDED : (weight_t)cutoff;
  opts.flags = BPATH_BOUND_INCLUSIVE;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(self->ws, &self->g, seeds, NULL, n_seeds, &opts,
                             self->buf, self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  if (st != BPATH_OK) {
    PyErr_Format(PyExc_RuntimeError, "bpath_nx: solver error: %s",
                 bpath_status_str(st));
    return NULL;
  }

  PyObject *nearest = _PyDict_NewPresized((Py_ssize_t)n_settled);
  PyObject *dists = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!nearest || !dists) {
    Py_XDECREF(nearest);
    Py_XDECREF(dists);
    return NULL;
  }
  for (node_t i = 0; i < n_settled; ++i) {
    PyObject *v_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)self->buf[i].v);
    node_t r = self->buf[i].root < self->g.n ? self->buf[i].root : self->buf[i].v;
    PyObject *r_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)r);
    PyObject *d_obj = PyFloat_FromDouble((double)self->buf[i].d);
    if (!d_obj || PyDict_SetItem(nearest, v_obj, r_obj) < 0 ||
        PyDict_SetItem(dists, v_obj, d_obj) < 0) {
      Py_XDECREF(d_obj);
      Py_DECREF(nearest);
      Py_DECREF(dists);
      return NULL;
    }
    Py_DECREF(d_obj);
  }
  return Py_BuildValue("(NN)", nearest, dists);
}

static PyObject *BpathCsr_num_nodes(BpathCsrObject *self, PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.n);
}

static PyObject *BpathCsr_num_arcs(BpathCsrObject *self, PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.m);
}

static PyMethodDef BpathCsr_methods[] = {
    {"from_nx_adj", (PyCFunction)BpathCsr_from_nx_adj, METH_VARARGS | METH_CLASS,
     "Build a CSR graph directly from NetworkX G._adj in two linear C passes."},
    {"solve", (PyCFunction)BpathCsr_solve, METH_VARARGS,
     "Run bounded multi-source bpath_query_sparse_ws (GIL released) returning dicts."},
    {"shortest_path_p2p", (PyCFunction)BpathCsr_shortest_path_p2p, METH_VARARGS,
     "Run exact point-to-point shortest path with BPATH_STOP_ANY_TARGET (GIL released)."},
    {"ego_nodes", (PyCFunction)BpathCsr_ego_nodes, METH_VARARGS,
     "Return all nodes within distance radius using sublinear bpath_query_sparse_ws."},
    {"voronoi", (PyCFunction)BpathCsr_voronoi, METH_VARARGS,
     "Single-pass multi-source Voronoi catchment partitioning."},
    {"num_nodes", (PyCFunction)BpathCsr_num_nodes, METH_NOARGS, "Return vertex count."},
    {"num_arcs", (PyCFunction)BpathCsr_num_arcs, METH_NOARGS, "Return directed arc count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathCsrType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathCsr",
    .tp_basicsize = sizeof(BpathCsrObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathCsr_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Opaque C99 bpath CSR graph + reusable workspace.",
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
