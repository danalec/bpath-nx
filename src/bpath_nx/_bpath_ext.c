#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pythread.h>

#include "bpath.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Forward declarations of CPython extension types.
static PyTypeObject BpathCsrType;
static PyTypeObject BpathLandmarksType;
static PyTypeObject BpathTurnTableType;
static PyTypeObject BpathProfileType;
static PyTypeObject BpathProfileSetType;
static PyTypeObject BpathCompactCsrType;

// Map bpath_status error codes to appropriate Python exception classes.
static PyObject *raise_bpath_error(bpath_status st) {
  PyObject *exc = PyExc_RuntimeError;
  switch (st) {
  case BPATH_ERR_NO_SEEDS:
  case BPATH_ERR_BAD_SOURCE:
  case BPATH_ERR_DUPLICATE_SEEDS:
  case BPATH_ERR_BAD_BUDGET:
  case BPATH_ERR_BAD_TARGET:
  case BPATH_ERR_INVALID_WEIGHT:
  case BPATH_ERR_INVALID_SEED_POTENTIALS:
  case BPATH_ERR_BAD_ARG:
    exc = PyExc_ValueError;
    break;
  default:
    exc = PyExc_RuntimeError;
    break;
  }
  PyErr_Format(exc, "bpath_nx: %s", bpath_status_str(st));
  return NULL;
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

static PyObject *build_path_list(PyObject *nodes_list, const node_t *path_buf,
                                 node_t path_len) {
  PyObject *plist = PyList_New((Py_ssize_t)path_len);
  if (!plist) {
    return NULL;
  }
  for (node_t k = 0; k < path_len; ++k) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)path_buf[k]);
    Py_INCREF(obj);
    PyList_SET_ITEM(plist, (Py_ssize_t)k, obj);
  }
  return plist;
}

static PyObject *build_path_list_u32(PyObject *nodes_list,
                                     const uint32_t *path_buf,
                                     uint32_t path_len) {
  PyObject *plist = PyList_New((Py_ssize_t)path_len);
  if (!plist) {
    return NULL;
  }
  for (uint32_t k = 0; k < path_len; ++k) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)path_buf[k]);
    Py_INCREF(obj);
    PyList_SET_ITEM(plist, (Py_ssize_t)k, obj);
  }
  return plist;
}

// ============================================================================
// BpathCsrObject (Full 64-bit double CSR + lazy BiCsrGraph + thread-safe WS)
// ============================================================================

typedef struct {
  PyObject_HEAD
  bpath_graph g;
  PyThread_type_lock lock;
  bpath_workspace *ws;
  bpath_entry *buf;
  node_t *path_buf;
  bpath_bi_graph bi;
  int bi_ready;
} BpathCsrObject;

typedef struct {
  PyObject_HEAD
  bpath_landmarks lm;
  PyObject *csr_ref; // keeps owning BpathCsrObject alive
} BpathLandmarksObject;

typedef struct {
  PyObject_HEAD
  bpath_turn_table tt;
} BpathTurnTableObject;

typedef struct {
  PyObject_HEAD
  bpath_profile prof;
} BpathProfileObject;

typedef struct {
  PyObject_HEAD
  BpathCsrObject *csr; // owned reference
  BpathProfileObject **profiles;
  size_t num_profiles;
  int32_t *arc_prof_idx; // length csr->g.m; -1 => static csr->g.edges[arc].w
  node_t m;
} BpathProfileSetObject;

typedef struct {
  PyObject_HEAD
  bpath_compact_graph g;
  PyThread_type_lock lock;
  bpath_compact_workspace *ws;
  bpath_compact_entry *buf;
  uint32_t *path_buf;
} BpathCompactCsrObject;

static void BpathCsr_dealloc(BpathCsrObject *self) {
  if (self->bi_ready) {
    bpath_bi_graph_free(&self->bi); // owns_fwd == 0, frees only rev
    self->bi_ready = 0;
  }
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
  free(self->path_buf);
  self->path_buf = NULL;
  if (self->lock) {
    PyThread_free_lock(self->lock);
    self->lock = NULL;
  }
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// Check out cached (ws, buf, path_buf) under self->lock, or allocate a fresh
// exclusive set on contention / re-entrancy.
static int csr_acquire_scratch(BpathCsrObject *self, bpath_workspace **out_ws,
                               bpath_entry **out_buf, node_t **out_pbuf) {
  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;

  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  ws = self->ws;
  buf = self->buf;
  pbuf = self->path_buf;
  self->ws = NULL;
  self->buf = NULL;
  self->path_buf = NULL;
  PyThread_release_lock(self->lock);

  const node_t n = self->g.n;
  if (ws != NULL && (n == 0 || (buf != NULL && pbuf != NULL))) {
    *out_ws = ws;
    if (out_buf) {
      *out_buf = buf;
    }
    if (out_pbuf) {
      *out_pbuf = pbuf;
    }
    return 0;
  }

  if (ws == NULL) {
    ws = bpath_workspace_create();
  }
  if (n > 0 && buf == NULL) {
    buf = (bpath_entry *)malloc((size_t)n * sizeof(bpath_entry));
  }
  if (n > 0 && pbuf == NULL) {
    pbuf = (node_t *)malloc((size_t)n * sizeof(node_t));
  }
  if (ws == NULL || (n > 0 && (buf == NULL || pbuf == NULL))) {
    if (ws) {
      bpath_workspace_destroy(ws);
    }
    free(buf);
    free(pbuf);
    PyErr_NoMemory();
    return -1;
  }
  *out_ws = ws;
  if (out_buf) {
    *out_buf = buf;
  }
  if (out_pbuf) {
    *out_pbuf = pbuf;
  }
  return 0;
}

static void csr_release_scratch(BpathCsrObject *self, bpath_workspace *ws,
                                bpath_entry *buf, node_t *pbuf) {
  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  if (self->ws == NULL) {
    self->ws = ws;
    self->buf = buf;
    self->path_buf = pbuf;
    ws = NULL;
    buf = NULL;
    pbuf = NULL;
  }
  PyThread_release_lock(self->lock);

  if (ws != NULL) {
    bpath_workspace_destroy(ws);
  }
  free(buf);
  free(pbuf);
}

// Thread-safe lazy construction of transposed reverse CSR (bpath_bi_graph).
static int csr_ensure_bi(BpathCsrObject *self) {
  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  int ready = self->bi_ready;
  PyThread_release_lock(self->lock);
  if (ready) {
    return 0;
  }

  bpath_bi_graph tmp;
  memset(&tmp, 0, sizeof(tmp));
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_bi_graph_from_csr(&self->g, 0, &tmp);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    raise_bpath_error(st);
    return -1;
  }

  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  if (!self->bi_ready) {
    self->bi = tmp;
    self->bi_ready = 1;
    memset(&tmp, 0, sizeof(tmp));
  }
  PyThread_release_lock(self->lock);

  if (tmp.rev.offset != NULL || tmp.rev.edges != NULL) {
    bpath_bi_graph_free(&tmp);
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

static int append_arc(PyObject *node_to_idx, PyObject *v_obj, PyObject *attr,
                      PyObject *weight_key, double default_w, node_t n,
                      Edge **edges_p, uint64_t *cap_p, uint64_t *cur_p,
                      double *sum_w_p) {
  double w = default_w;
  int wrc = extract_edge_weight(attr, weight_key, default_w, &w);
  if (wrc == 2) {
    return 0; // hidden edge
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

  // Pass 1: upper bound on arc count.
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

  // Pass 2: scatter non-hidden arcs.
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
          PyErr_SetString(
              PyExc_TypeError,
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
  self->path_buf = (n > 0) ? (node_t *)malloc((size_t)n * sizeof(node_t)) : NULL;
  memset(&self->bi, 0, sizeof(self->bi));
  self->bi_ready = 0;

  if (!self->lock || !self->ws || (n > 0 && (!self->buf || !self->path_buf))) {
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
    PyErr_SetString(PyExc_OverflowError,
                    "bpath_nx: sequence length exceeds uint32");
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
    path_by_node[v] = plist;
    Py_DECREF(plist);
  }

  free(path_by_node);
  return paths;

fail:
  free(path_by_node);
  Py_DECREF(paths);
  return NULL;
}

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
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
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
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }

  PyObject *lengths = build_lengths_dict(nodes_list, buf, n_settled);
  if (!lengths) {
    csr_release_scratch(self, ws, buf, pbuf);
    return NULL;
  }
  if (!return_paths) {
    csr_release_scratch(self, ws, buf, pbuf);
    return lengths;
  }
  PyObject *paths = build_paths_dict(nodes_list, buf, n_settled, self->g.n);
  csr_release_scratch(self, ws, buf, pbuf);
  if (!paths) {
    Py_DECREF(lengths);
    return NULL;
  }
  return Py_BuildValue("(NN)", lengths, paths);
}

// Helper for bounded or multi-source single-target P2P via bpath_query_sparse_ws.
static PyObject *run_target_sparse_p2p(BpathCsrObject *self,
                                       PyObject *nodes_list,
                                       const node_t *seeds, node_t n_seeds,
                                       node_t tgt, double cutoff,
                                       int negative_cutoff, int return_path) {
  for (node_t i = 0; i < n_seeds; ++i) {
    if (seeds[i] == tgt) {
      if (!return_path) {
        return PyFloat_FromDouble(0.0);
      }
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
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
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
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (n_settled == 0 || buf[n_settled - 1].v != tgt) {
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }

  double total_cost = (double)buf[n_settled - 1].d;
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble(total_cost);
  }

  size_t len = 0;
  node_t cur = tgt;
  for (Py_ssize_t i = (Py_ssize_t)n_settled - 1; i >= 0; --i) {
    if (buf[i].v == cur) {
      pbuf[len++] = cur;
      if (buf[i].pr == NODE_MAX || buf[i].pr == cur) {
        break;
      }
      cur = buf[i].pr;
    }
  }

  PyObject *plist = PyList_New((Py_ssize_t)len);
  if (!plist) {
    csr_release_scratch(self, ws, buf, pbuf);
    return NULL;
  }
  for (size_t k = 0; k < len; ++k) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)pbuf[len - 1 - k]);
    Py_INCREF(obj);
    PyList_SET_ITEM(plist, (Py_ssize_t)k, obj);
  }
  csr_release_scratch(self, ws, buf, pbuf);
  return Py_BuildValue("(dN)", total_cost, plist);
}

// csr.shortest_path_p2p(nodes_list, src_idx, tgt_idx, cutoff=None, return_path=True)
// Uses v0.2 bpath_shortest_path_ws (generational Dial2 u32 fast path) when unbounded.
static PyObject *BpathCsr_shortest_path_p2p(BpathCsrObject *self,
                                            PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  PyObject *cutoff_obj = Py_None;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!nn|Op", &PyList_Type, &nodes_list, &src_py,
                        &tgt_py, &cutoff_obj, &return_path)) {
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

  node_t src = (node_t)src_py;
  node_t tgt = (node_t)tgt_py;

  if (cutoff_obj != Py_None) {
    double cutoff = PyFloat_AsDouble(cutoff_obj);
    if (cutoff == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(cutoff)) {
      PyErr_SetString(PyExc_ValueError, "bpath_nx: cutoff must not be NaN");
      return NULL;
    }
    if (!isinf(cutoff) || cutoff < 0.0) {
      return run_target_sparse_p2p(self, nodes_list, &src, 1, tgt, cutoff,
                                   cutoff < 0.0, return_path);
    }
  }

  // Unbounded fast path: v0.2 bpath_shortest_path_ws.
  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_ws(ws, &self->g, src, tgt,
                              return_path ? pbuf : NULL,
                              return_path ? self->g.n : 0u, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list(nodes_list, pbuf, pres.path_len);
  csr_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// csr.shortest_path_multi_p2p(nodes_list, seeds_seq, tgt_idx, cutoff=None)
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

  PyObject *ret = run_target_sparse_p2p(self, nodes_list, seeds, n_seeds,
                                        (node_t)tgt_py, cutoff, negative_cutoff,
                                        1);
  free(seeds);
  return ret;
}

// csr.bidirectional_p2p(nodes_list, src_idx, tgt_idx, return_path=True)
static PyObject *BpathCsr_bidirectional_p2p(BpathCsrObject *self,
                                            PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!nn|p", &PyList_Type, &nodes_list, &src_py,
                        &tgt_py, &return_path)) {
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
  if (csr_ensure_bi(self) < 0) {
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_bidirectional_ws(
      ws, &self->bi, (node_t)src_py, (node_t)tgt_py, return_path ? pbuf : NULL,
      return_path ? self->g.n : 0u, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list(nodes_list, pbuf, pres.path_len);
  csr_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// csr.has_path(src_idx, tgt_idx) -> bool
static PyObject *BpathCsr_has_path(BpathCsrObject *self, PyObject *args) {
  Py_ssize_t src_py = 0, tgt_py = 0;
  if (!PyArg_ParseTuple(args, "nn", &src_py, &tgt_py)) {
    return NULL;
  }
  if (src_py < 0 || tgt_py < 0 || (uint64_t)src_py >= (uint64_t)self->g.n ||
      (uint64_t)tgt_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source or target out of range");
    return NULL;
  }
  if (src_py == tgt_py) {
    Py_RETURN_TRUE;
  }
  if (csr_ensure_bi(self) < 0) {
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_bidirectional_ws(ws, &self->bi, (node_t)src_py,
                                            (node_t)tgt_py, NULL, 0u, &pres);
  Py_END_ALLOW_THREADS

  csr_release_scratch(self, ws, buf, pbuf);
  if (st != BPATH_OK) {
    return raise_bpath_error(st);
  }
  return PyBool_FromLong(pres.found ? 1L : 0L);
}

typedef struct {
  PyObject *fn;
  PyObject *nodes_list;
  PyObject *goal_obj;
  int failed;
} PyAstarCtx;

static weight_t py_astar_heuristic_cb(node_t u, void *user_ctx) {
  PyAstarCtx *ctx = (PyAstarCtx *)user_ctx;
  if (ctx->failed) {
    return (weight_t)0.0;
  }
  PyObject *u_obj = PyList_GET_ITEM(ctx->nodes_list, (Py_ssize_t)u);
  PyObject *res = PyObject_CallFunctionObjArgs(ctx->fn, u_obj, ctx->goal_obj, NULL);
  if (!res) {
    ctx->failed = 1;
    return (weight_t)0.0;
  }
  double h = PyFloat_AsDouble(res);
  Py_DECREF(res);
  if (h == -1.0 && PyErr_Occurred()) {
    ctx->failed = 1;
    return (weight_t)0.0;
  }
  return (weight_t)h;
}

// csr.astar_p2p(nodes_list, src_idx, tgt_idx, heuristic=None, return_path=True)
static PyObject *BpathCsr_astar_p2p(BpathCsrObject *self, PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  PyObject *heur_obj = Py_None;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!nn|Op", &PyList_Type, &nodes_list, &src_py,
                        &tgt_py, &heur_obj, &return_path)) {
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
  if (heur_obj != Py_None && !PyCallable_Check(heur_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "bpath_nx: heuristic must be callable or None");
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;

  if (heur_obj == Py_None) {
    Py_BEGIN_ALLOW_THREADS
    st = bpath_shortest_path_ws(ws, &self->g, (node_t)src_py, (node_t)tgt_py,
                                return_path ? pbuf : NULL,
                                return_path ? self->g.n : 0u, &pres);
    Py_END_ALLOW_THREADS
  } else {
    PyAstarCtx ctx;
    ctx.fn = heur_obj;
    ctx.nodes_list = nodes_list;
    ctx.goal_obj = PyList_GET_ITEM(nodes_list, tgt_py);
    ctx.failed = 0;
    // GIL stays held because heuristic is a Python callable.
    st = bpath_shortest_path_astar_ws(
        ws, &self->g, (node_t)src_py, (node_t)tgt_py, py_astar_heuristic_cb,
        &ctx, return_path ? pbuf : NULL, return_path ? self->g.n : 0u, &pres);
    if (ctx.failed) {
      csr_release_scratch(self, ws, buf, pbuf);
      return NULL; // Python exception already set
    }
  }

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list(nodes_list, pbuf, pres.path_len);
  csr_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// csr.build_landmarks(k=16) -> BpathLandmarks
static PyObject *BpathCsr_build_landmarks(BpathCsrObject *self, PyObject *args) {
  Py_ssize_t k_py = 16;
  if (!PyArg_ParseTuple(args, "|n", &k_py)) {
    return NULL;
  }
  if (k_py < 0 || (uint64_t)k_py >= (uint64_t)(NODE_MAX - 1)) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_nx: landmark count k must be non-negative");
    return NULL;
  }
  if (csr_ensure_bi(self) < 0) {
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  BpathLandmarksObject *obj =
      (BpathLandmarksObject *)BpathLandmarksType.tp_alloc(&BpathLandmarksType, 0);
  if (!obj) {
    csr_release_scratch(self, ws, buf, pbuf);
    return NULL;
  }
  memset(&obj->lm, 0, sizeof(obj->lm));
  Py_INCREF(self);
  obj->csr_ref = (PyObject *)self;

  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_landmarks_build_ws(ws, &self->bi, (node_t)k_py, &obj->lm);
  Py_END_ALLOW_THREADS

  csr_release_scratch(self, ws, buf, pbuf);
  if (st != BPATH_OK) {
    Py_DECREF(obj);
    return raise_bpath_error(st);
  }
  return (PyObject *)obj;
}

// csr.alt_p2p(nodes_list, landmarks, src_idx, tgt_idx, bidirectional=True, return_path=True)
static PyObject *BpathCsr_alt_p2p(BpathCsrObject *self, PyObject *args) {
  PyObject *nodes_list = NULL;
  BpathLandmarksObject *lm_obj = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  int bidirectional = 1;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!O!nn|pp", &PyList_Type, &nodes_list,
                        &BpathLandmarksType, &lm_obj, &src_py, &tgt_py,
                        &bidirectional, &return_path)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }
  if (lm_obj->lm.n != self->g.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_nx: landmarks vertex count does not match graph");
    return NULL;
  }
  if (src_py < 0 || tgt_py < 0 || (uint64_t)src_py >= (uint64_t)self->g.n ||
      (uint64_t)tgt_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source or target out of range");
    return NULL;
  }
  if (bidirectional && csr_ensure_bi(self) < 0) {
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  if (bidirectional) {
    st = bpath_shortest_path_bidirectional_alt_ws(
        ws, &self->bi, &lm_obj->lm, (node_t)src_py, (node_t)tgt_py,
        return_path ? pbuf : NULL, return_path ? self->g.n : 0u, &pres);
  } else {
    st = bpath_shortest_path_alt_ws(
        ws, &self->g, &lm_obj->lm, (node_t)src_py, (node_t)tgt_py,
        return_path ? pbuf : NULL, return_path ? self->g.n : 0u, &pres);
  }
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list(nodes_list, pbuf, pres.path_len);
  csr_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// csr.shortest_path_with_turns(nodes_list, turn_table, src_idx, tgt_idx, return_path=True)
static PyObject *BpathCsr_shortest_path_with_turns(BpathCsrObject *self,
                                                   PyObject *args) {
  PyObject *nodes_list = NULL;
  BpathTurnTableObject *tt_obj = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!O!nn|p", &PyList_Type, &nodes_list,
                        &BpathTurnTableType, &tt_obj, &src_py, &tgt_py,
                        &return_path)) {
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

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  // Turn-restricted P-loops may revisit vertices (up to m + 1 vertices).
  node_t *turn_buf = NULL;
  node_t cap = 0;
  if (return_path) {
    cap = (self->g.m > self->g.n ? self->g.m : self->g.n) + 1u;
    if (cap <= self->g.n && pbuf != NULL) {
      turn_buf = pbuf;
    } else {
      turn_buf = (node_t *)malloc((size_t)cap * sizeof(node_t));
      if (!turn_buf) {
        csr_release_scratch(self, ws, buf, pbuf);
        return PyErr_NoMemory();
      }
    }
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_with_turns_ws(ws, &self->g, &tt_obj->tt,
                                         (node_t)src_py, (node_t)tgt_py,
                                         turn_buf, cap, &pres);
  Py_END_ALLOW_THREADS

  if (st == BPATH_ERR_TRUNCATED && return_path && pres.found && pres.path_len > cap) {
    node_t new_cap = pres.path_len;
    node_t *bigger = (node_t *)malloc((size_t)new_cap * sizeof(node_t));
    if (!bigger) {
      if (turn_buf != pbuf) {
        free(turn_buf);
      }
      csr_release_scratch(self, ws, buf, pbuf);
      return PyErr_NoMemory();
    }
    if (turn_buf != pbuf) {
      free(turn_buf);
    }
    turn_buf = bigger;
    cap = new_cap;
    Py_BEGIN_ALLOW_THREADS
    st = bpath_shortest_path_with_turns_ws(ws, &self->g, &tt_obj->tt,
                                           (node_t)src_py, (node_t)tgt_py,
                                           turn_buf, cap, &pres);
    Py_END_ALLOW_THREADS
  }

  if (st != BPATH_OK) {
    if (turn_buf != pbuf) {
      free(turn_buf);
    }
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    if (turn_buf != pbuf) {
      free(turn_buf);
    }
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list(nodes_list, turn_buf, pres.path_len);
  if (turn_buf != pbuf) {
    free(turn_buf);
  }
  csr_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// Pure-C FIFO travel-time callback (runs with GIL completely released!).
static weight_t profile_set_eval_cb(node_t arc_idx, weight_t depart_t,
                                    void *user_ctx) {
  const BpathProfileSetObject *ps = (const BpathProfileSetObject *)user_ctx;
  int32_t pi = ps->arc_prof_idx[arc_idx];
  if (pi < 0) {
    return ps->csr->g.edges[arc_idx].w;
  }
  return (weight_t)bpath_profile_eval(&ps->profiles[pi]->prof, (double)depart_t);
}

// csr.shortest_path_time_dependent(nodes_list, profile_set, src_idx, tgt_idx, departure_time=0.0, return_path=True)
static PyObject *BpathCsr_shortest_path_time_dependent(BpathCsrObject *self,
                                                       PyObject *args) {
  PyObject *nodes_list = NULL;
  BpathProfileSetObject *ps_obj = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  double depart_t = 0.0;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!O!nn|dp", &PyList_Type, &nodes_list,
                        &BpathProfileSetType, &ps_obj, &src_py, &tgt_py,
                        &depart_t, &return_path)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }
  if (ps_obj->csr != self) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_nx: ProfileSet was not built for this graph/weight");
    return NULL;
  }
  if (src_py < 0 || tgt_py < 0 || (uint64_t)src_py >= (uint64_t)self->g.n ||
      (uint64_t)tgt_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source or target out of range");
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_time_dependent_ws(
      ws, &self->g, (node_t)src_py, (node_t)tgt_py, (weight_t)depart_t,
      profile_set_eval_cb, ps_obj, return_path ? pbuf : NULL,
      return_path ? self->g.n : 0u, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    csr_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    csr_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list(nodes_list, pbuf, pres.path_len);
  csr_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// csr.solve_time_dependent(nodes_list, profile_set, seeds_seq, departure_time=0.0) -> dict[Node, float]
static PyObject *BpathCsr_solve_time_dependent(BpathCsrObject *self,
                                               PyObject *args) {
  PyObject *nodes_list = NULL;
  BpathProfileSetObject *ps_obj = NULL;
  PyObject *seeds_obj = NULL;
  double depart_t = 0.0;
  if (!PyArg_ParseTuple(args, "O!O!O|d", &PyList_Type, &nodes_list,
                        &BpathProfileSetType, &ps_obj, &seeds_obj, &depart_t)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, self->g.n) < 0) {
    return NULL;
  }
  if (ps_obj->csr != self) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_nx: ProfileSet was not built for this graph/weight");
    return NULL;
  }

  node_t *seeds = NULL;
  node_t n_seeds = 0;
  if (parse_node_seq(seeds_obj, self->g.n, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds == 0) {
    free(seeds);
    return PyDict_New();
  }

  const node_t n = self->g.n;
  weight_t *arrival = (weight_t *)malloc((size_t)n * sizeof(weight_t));
  if (!arrival) {
    free(seeds);
    return PyErr_NoMemory();
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    free(arrival);
    free(seeds);
    return NULL;
  }

  bpath_result res;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_solve_time_dependent_ws(ws, &self->g, seeds, n_seeds,
                                     (weight_t)depart_t, profile_set_eval_cb,
                                     ps_obj, arrival, NULL, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  csr_release_scratch(self, ws, buf, pbuf);

  if (st != BPATH_OK) {
    free(arrival);
    return raise_bpath_error(st);
  }

  PyObject *out = _PyDict_NewPresized((Py_ssize_t)res.settled_count);
  if (!out) {
    free(arrival);
    return NULL;
  }
  for (node_t v = 0; v < n; ++v) {
    if (isfinite((double)arrival[v])) {
      PyObject *key = PyList_GET_ITEM(nodes_list, (Py_ssize_t)v);
      PyObject *val = PyFloat_FromDouble((double)arrival[v]);
      if (!val || PyDict_SetItem(out, key, val) < 0) {
        Py_XDECREF(val);
        Py_DECREF(out);
        free(arrival);
        return NULL;
      }
      Py_DECREF(val);
    }
  }
  free(arrival);
  return out;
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
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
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
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }

  PyObject *out = PyList_New((Py_ssize_t)n_settled);
  if (!out) {
    csr_release_scratch(self, ws, buf, pbuf);
    return NULL;
  }
  for (node_t i = 0; i < n_settled; ++i) {
    PyObject *obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)buf[i].v);
    Py_INCREF(obj);
    PyList_SET_ITEM(out, (Py_ssize_t)i, obj);
  }
  csr_release_scratch(self, ws, buf, pbuf);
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
  node_t *pbuf = NULL;
  if (csr_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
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
    csr_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }

  PyObject *nearest = _PyDict_NewPresized((Py_ssize_t)n_settled);
  PyObject *dists = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!nearest || !dists) {
    Py_XDECREF(nearest);
    Py_XDECREF(dists);
    csr_release_scratch(self, ws, buf, pbuf);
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
      csr_release_scratch(self, ws, buf, pbuf);
      return NULL;
    }
    Py_DECREF(d_obj);
  }
  csr_release_scratch(self, ws, buf, pbuf);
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

static PyObject *BpathCsr_memory_bytes(BpathCsrObject *self,
                                       PyObject *Py_UNUSED(ignored)) {
  size_t bytes = ((size_t)self->g.n + 1u) * sizeof(node_t) +
                 (size_t)self->g.m * sizeof(Edge);
  return PyLong_FromSize_t(bytes);
}

static PyMethodDef BpathCsr_methods[] = {
    {"from_nx_adj", (PyCFunction)BpathCsr_from_nx_adj,
     METH_VARARGS | METH_CLASS,
     "Build a CSR graph directly from NetworkX G._adj (dict or Mapping view)."},
    {"solve", (PyCFunction)BpathCsr_solve, METH_VARARGS,
     "Run bounded multi-source bpath_query_sparse_ws (GIL released) returning dicts."},
    {"shortest_path_p2p", (PyCFunction)BpathCsr_shortest_path_p2p, METH_VARARGS,
     "Run exact point-to-point shortest path (v0.2 bpath_shortest_path_ws when unbounded)."},
    {"shortest_path_multi_p2p", (PyCFunction)BpathCsr_shortest_path_multi_p2p,
     METH_VARARGS,
     "Run exact multi-source shortest path to a target with BPATH_STOP_ANY_TARGET."},
    {"bidirectional_p2p", (PyCFunction)BpathCsr_bidirectional_p2p, METH_VARARGS,
     "Run exact bidirectional Dijkstra P2P via lazy BiCsrGraph (GIL released)."},
    {"has_path", (PyCFunction)BpathCsr_has_path, METH_VARARGS,
     "Check reachability from src to tgt via bidirectional search (GIL released)."},
    {"astar_p2p", (PyCFunction)BpathCsr_astar_p2p, METH_VARARGS,
     "Run exact A* shortest path with optional Python heuristic(u, goal)."},
    {"build_landmarks", (PyCFunction)BpathCsr_build_landmarks, METH_VARARGS,
     "Build farthest-point peripheral ALT landmarks (GIL released)."},
    {"alt_p2p", (PyCFunction)BpathCsr_alt_p2p, METH_VARARGS,
     "Run exact ALT or symmetric Bi-ALT P2P query using prebuilt landmarks (GIL released)."},
    {"shortest_path_with_turns", (PyCFunction)BpathCsr_shortest_path_with_turns,
     METH_VARARGS,
     "Run arc-state P2P shortest path honoring turn restrictions & penalties (GIL released)."},
    {"shortest_path_time_dependent",
     (PyCFunction)BpathCsr_shortest_path_time_dependent, METH_VARARGS,
     "Run FIFO time-dependent P2P shortest path over a C BpathProfileSet (GIL released)."},
    {"solve_time_dependent", (PyCFunction)BpathCsr_solve_time_dependent,
     METH_VARARGS,
     "Run multi-source FIFO time-dependent earliest-arrival solver (GIL released)."},
    {"ego_nodes", (PyCFunction)BpathCsr_ego_nodes, METH_VARARGS,
     "Return all nodes within distance radius using sublinear bpath_query_sparse_ws."},
    {"voronoi", (PyCFunction)BpathCsr_voronoi, METH_VARARGS,
     "Single-pass multi-source Voronoi catchment partitioning."},
    {"num_nodes", (PyCFunction)BpathCsr_num_nodes, METH_NOARGS,
     "Return vertex count."},
    {"num_arcs", (PyCFunction)BpathCsr_num_arcs, METH_NOARGS,
     "Return directed arc count."},
    {"memory_bytes", (PyCFunction)BpathCsr_memory_bytes, METH_NOARGS,
     "Return CSR graph array footprint in bytes."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathCsrType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathCsr",
    .tp_basicsize = sizeof(BpathCsrObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathCsr_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Opaque C99 bpath v0.2 CSR graph + lazy BiCsrGraph + thread-safe workspace.",
    .tp_methods = BpathCsr_methods,
};

// ============================================================================
// BpathLandmarksObject (Peripheral ALT / Bi-ALT Landmarks)
// ============================================================================

static void BpathLandmarks_dealloc(BpathLandmarksObject *self) {
  bpath_landmarks_free(&self->lm);
  Py_XDECREF(self->csr_ref);
  self->csr_ref = NULL;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *BpathLandmarks_num_landmarks(BpathLandmarksObject *self,
                                              PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->lm.k);
}

static PyObject *BpathLandmarks_selected(BpathLandmarksObject *self,
                                         PyObject *Py_UNUSED(ignored)) {
  PyObject *out = PyList_New((Py_ssize_t)self->lm.k);
  if (!out) {
    return NULL;
  }
  for (node_t i = 0; i < self->lm.k; ++i) {
    PyObject *idx = PyLong_FromUnsignedLong((unsigned long)self->lm.selected[i]);
    if (!idx) {
      Py_DECREF(out);
      return NULL;
    }
    PyList_SET_ITEM(out, (Py_ssize_t)i, idx);
  }
  return out;
}

static PyObject *BpathLandmarks_heuristic_forward(BpathLandmarksObject *self,
                                                  PyObject *args) {
  Py_ssize_t u_py = 0, goal_py = 0;
  if (!PyArg_ParseTuple(args, "nn", &u_py, &goal_py)) {
    return NULL;
  }
  if (u_py < 0 || goal_py < 0 || (uint64_t)u_py >= (uint64_t)self->lm.n ||
      (uint64_t)goal_py >= (uint64_t)self->lm.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: vertex index out of range");
    return NULL;
  }
  return PyFloat_FromDouble(bpath_landmarks_heuristic_forward(
      &self->lm, (node_t)u_py, (node_t)goal_py));
}

static PyObject *BpathLandmarks_heuristic_backward(BpathLandmarksObject *self,
                                                   PyObject *args) {
  Py_ssize_t start_py = 0, u_py = 0;
  if (!PyArg_ParseTuple(args, "nn", &start_py, &u_py)) {
    return NULL;
  }
  if (start_py < 0 || u_py < 0 || (uint64_t)start_py >= (uint64_t)self->lm.n ||
      (uint64_t)u_py >= (uint64_t)self->lm.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: vertex index out of range");
    return NULL;
  }
  return PyFloat_FromDouble(bpath_landmarks_heuristic_backward(
      &self->lm, (node_t)start_py, (node_t)u_py));
}

static PyMethodDef BpathLandmarks_methods[] = {
    {"num_landmarks", (PyCFunction)BpathLandmarks_num_landmarks, METH_NOARGS,
     "Return number of landmarks k."},
    {"selected_indices", (PyCFunction)BpathLandmarks_selected, METH_NOARGS,
     "Return list of selected landmark vertex indices."},
    {"heuristic_forward", (PyCFunction)BpathLandmarks_heuristic_forward,
     METH_VARARGS, "Evaluate admissible forward ALT lower bound h_f(u, goal)."},
    {"heuristic_backward", (PyCFunction)BpathLandmarks_heuristic_backward,
     METH_VARARGS, "Evaluate admissible backward ALT lower bound h_b(start, u)."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathLandmarksType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathLandmarks",
    .tp_basicsize = sizeof(BpathLandmarksObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathLandmarks_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Precomputed peripheral ALT/Bi-ALT landmark table.",
    .tp_methods = BpathLandmarks_methods,
};

// ============================================================================
// BpathTurnTableObject (Edge-Based Turn Restrictions & Penalties)
// ============================================================================

static void BpathTurnTable_dealloc(BpathTurnTableObject *self) {
  bpath_turn_table_free(&self->tt);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// BpathTurnTable.from_rules(rules_seq, u_turn_penalty=0.0)
// rules_seq items: (u_idx, v_idx, w_idx, penalty_or_None)
static PyObject *BpathTurnTable_from_rules(PyTypeObject *type, PyObject *args) {
  PyObject *rules_obj = NULL;
  PyObject *uturn_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O|O", &rules_obj, &uturn_obj)) {
    return NULL;
  }

  weight_t u_turn_pen = (weight_t)0.0;
  if (uturn_obj != Py_None) {
    double up = PyFloat_AsDouble(uturn_obj);
    if (up == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(up) || up < 0.0) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_nx: u_turn_penalty must be non-negative (or inf)");
      return NULL;
    }
    u_turn_pen = isinf(up) ? WEIGHT_MAX : (weight_t)up;
  }

  PyObject *fast = PySequence_Fast(
      rules_obj, "bpath_nx: rules must be a sequence of (u, v, w, penalty)");
  if (!fast) {
    return NULL;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  bpath_turn_rule *rules = NULL;
  if (len > 0) {
    rules = (bpath_turn_rule *)malloc((size_t)len * sizeof(bpath_turn_rule));
    if (!rules) {
      Py_DECREF(fast);
      return PyErr_NoMemory();
    }
  }

  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    Py_ssize_t u_py = 0, v_py = 0, w_py = 0;
    PyObject *pen_obj = Py_None;
    if (!PyArg_ParseTuple(items[i], "nnn|O", &u_py, &v_py, &w_py, &pen_obj)) {
      free(rules);
      Py_DECREF(fast);
      return NULL;
    }
    if (u_py < 0 || v_py < 0 || w_py < 0 ||
        (uint64_t)u_py >= (uint64_t)(NODE_MAX - 1) ||
        (uint64_t)v_py >= (uint64_t)(NODE_MAX - 1) ||
        (uint64_t)w_py >= (uint64_t)(NODE_MAX - 1)) {
      free(rules);
      Py_DECREF(fast);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_nx: turn rule vertex index out of range");
      return NULL;
    }
    if (pen_obj == Py_None) {
      rules[i] = bpath_turn_forbidden((node_t)u_py, (node_t)v_py, (node_t)w_py);
    } else {
      double p = PyFloat_AsDouble(pen_obj);
      if (p == -1.0 && PyErr_Occurred()) {
        free(rules);
        Py_DECREF(fast);
        return NULL;
      }
      if (isnan(p) || p < 0.0) {
        free(rules);
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError,
                        "bpath_nx: turn penalty must be non-negative (or inf/None)");
        return NULL;
      }
      rules[i] = bpath_turn_penalty((node_t)u_py, (node_t)v_py, (node_t)w_py,
                                    isinf(p) ? WEIGHT_MAX : (weight_t)p);
    }
  }
  Py_DECREF(fast);

  BpathTurnTableObject *self = (BpathTurnTableObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(rules);
    return NULL;
  }
  memset(&self->tt, 0, sizeof(self->tt));

  bpath_status st =
      bpath_turn_table_create(rules, (size_t)len, u_turn_pen, &self->tt);
  free(rules);
  if (st != BPATH_OK) {
    Py_DECREF(self);
    return raise_bpath_error(st);
  }
  return (PyObject *)self;
}

static PyObject *BpathTurnTable_penalty(BpathTurnTableObject *self,
                                        PyObject *args) {
  Py_ssize_t u_py = 0, v_py = 0, w_py = 0;
  if (!PyArg_ParseTuple(args, "nnn", &u_py, &v_py, &w_py)) {
    return NULL;
  }
  if (u_py < 0 || v_py < 0 || w_py < 0) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: vertex index must be >= 0");
    return NULL;
  }
  weight_t p =
      bpath_turn_table_penalty(&self->tt, (node_t)u_py, (node_t)v_py, (node_t)w_py);
  return PyFloat_FromDouble((double)p);
}

static PyObject *BpathTurnTable_num_rules(BpathTurnTableObject *self,
                                          PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromSize_t(self->tt.len);
}

static PyMethodDef BpathTurnTable_methods[] = {
    {"from_rules", (PyCFunction)BpathTurnTable_from_rules,
     METH_VARARGS | METH_CLASS,
     "Build a compact sorted turn table with inline 4096-bit L1 (u, v) filter."},
    {"penalty", (PyCFunction)BpathTurnTable_penalty, METH_VARARGS,
     "Query turn penalty for (u, v, w) (inf if forbidden)."},
    {"num_rules", (PyCFunction)BpathTurnTable_num_rules, METH_NOARGS,
     "Return deduplicated turn rule count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathTurnTableType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathTurnTable",
    .tp_basicsize = sizeof(BpathTurnTableObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathTurnTable_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Compact turn restriction and penalty table with L1 approach filter.",
    .tp_methods = BpathTurnTable_methods,
};

// ============================================================================
// BpathProfileObject & BpathProfileSetObject (FIFO Time-Dependent Profiles)
// ============================================================================

static void BpathProfile_dealloc(BpathProfileObject *self) {
  bpath_profile_free(&self->prof);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// BpathProfile.create(points_seq, period=0.0)
static PyObject *BpathProfile_create(PyTypeObject *type, PyObject *args) {
  PyObject *pts_obj = NULL;
  double period = 0.0;
  if (!PyArg_ParseTuple(args, "O|d", &pts_obj, &period)) {
    return NULL;
  }

  PyObject *fast =
      PySequence_Fast(pts_obj, "bpath_nx: points must be a sequence of (t, w)");
  if (!fast) {
    return NULL;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  if (len == 0) {
    Py_DECREF(fast);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_nx: travel-time profile requires at least one point");
    return NULL;
  }
  bpath_profile_point *pts =
      (bpath_profile_point *)malloc((size_t)len * sizeof(bpath_profile_point));
  if (!pts) {
    Py_DECREF(fast);
    return PyErr_NoMemory();
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    double t = 0.0, w = 0.0;
    if (!PyArg_ParseTuple(items[i], "dd", &t, &w)) {
      free(pts);
      Py_DECREF(fast);
      return NULL;
    }
    pts[i].t = t;
    pts[i].w = w;
  }
  Py_DECREF(fast);

  BpathProfileObject *self = (BpathProfileObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(pts);
    return NULL;
  }
  memset(&self->prof, 0, sizeof(self->prof));

  bpath_status st = bpath_profile_create(pts, (size_t)len, period, &self->prof);
  free(pts);
  if (st != BPATH_OK) {
    Py_DECREF(self);
    return raise_bpath_error(st);
  }
  return (PyObject *)self;
}

static PyObject *BpathProfile_eval(BpathProfileObject *self, PyObject *args) {
  double depart_t = 0.0;
  if (!PyArg_ParseTuple(args, "d", &depart_t)) {
    return NULL;
  }
  return PyFloat_FromDouble(bpath_profile_eval(&self->prof, depart_t));
}

static PyObject *BpathProfile_period(BpathProfileObject *self,
                                     PyObject *Py_UNUSED(ignored)) {
  return PyFloat_FromDouble(self->prof.period);
}

static PyObject *BpathProfile_num_points(BpathProfileObject *self,
                                         PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromSize_t(self->prof.len);
}

static PyMethodDef BpathProfile_methods[] = {
    {"create", (PyCFunction)BpathProfile_create, METH_VARARGS | METH_CLASS,
     "Create and FIFO-validate a piecewise-linear travel-time profile."},
    {"eval", (PyCFunction)BpathProfile_eval, METH_VARARGS,
     "Evaluate travel time at departure time depart_t."},
    {"period", (PyCFunction)BpathProfile_period, METH_NOARGS,
     "Return profile period (0.0 for non-periodic)."},
    {"num_points", (PyCFunction)BpathProfile_num_points, METH_NOARGS,
     "Return breakpoint count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathProfileType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathProfile",
    .tp_basicsize = sizeof(BpathProfileObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathProfile_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Validated FIFO piecewise-linear travel-time profile.",
    .tp_methods = BpathProfile_methods,
};

static void BpathProfileSet_dealloc(BpathProfileSetObject *self) {
  if (self->profiles) {
    for (size_t i = 0; i < self->num_profiles; ++i) {
      Py_XDECREF(self->profiles[i]);
    }
    free(self->profiles);
    self->profiles = NULL;
  }
  free(self->arc_prof_idx);
  self->arc_prof_idx = NULL;
  Py_XDECREF(self->csr);
  self->csr = NULL;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// BpathProfileSet.build(csr, edge_profiles_dict, default_profile=None)
// edge_profiles_dict maps (u_idx, v_idx) -> BpathProfile.
static PyObject *BpathProfileSet_build(PyTypeObject *type, PyObject *args) {
  BpathCsrObject *csr = NULL;
  PyObject *edge_map = NULL;
  PyObject *default_prof = Py_None;
  if (!PyArg_ParseTuple(args, "O!O!|O", &BpathCsrType, &csr, &PyDict_Type,
                        &edge_map, &default_prof)) {
    return NULL;
  }
  if (default_prof != Py_None &&
      !PyObject_TypeCheck(default_prof, &BpathProfileType)) {
    PyErr_SetString(PyExc_TypeError,
                    "bpath_nx: default_profile must be a BpathProfile or None");
    return NULL;
  }

  const node_t n = csr->g.n;
  const node_t m = csr->g.m;

  int32_t *arc_prof_idx = NULL;
  if (m > 0) {
    arc_prof_idx = (int32_t *)malloc((size_t)m * sizeof(int32_t));
    if (!arc_prof_idx) {
      return PyErr_NoMemory();
    }
    for (node_t i = 0; i < m; ++i) {
      arc_prof_idx[i] = -1;
    }
  }

  // Deduplicate BpathProfile objects into a compact array via Python dict id->slot.
  size_t prof_cap = 16;
  size_t num_prof = 0;
  BpathProfileObject **profiles =
      (BpathProfileObject **)malloc(prof_cap * sizeof(BpathProfileObject *));
  if (!profiles) {
    free(arc_prof_idx);
    return PyErr_NoMemory();
  }

  int32_t default_slot = -1;
  if (default_prof != Py_None) {
    Py_INCREF(default_prof);
    profiles[0] = (BpathProfileObject *)default_prof;
    num_prof = 1;
    default_slot = 0;
    for (node_t i = 0; i < m; ++i) {
      arc_prof_idx[i] = default_slot;
    }
  }

  PyObject *seen = PyDict_New();
  if (!seen) {
    for (size_t i = 0; i < num_prof; ++i) {
      Py_DECREF(profiles[i]);
    }
    free(profiles);
    free(arc_prof_idx);
    return NULL;
  }
  if (default_prof != Py_None) {
    PyObject *zero = PyLong_FromLong(0);
    if (!zero || PyDict_SetItem(seen, default_prof, zero) < 0) {
      Py_XDECREF(zero);
      Py_DECREF(seen);
      for (size_t i = 0; i < num_prof; ++i) {
        Py_DECREF(profiles[i]);
      }
      free(profiles);
      free(arc_prof_idx);
      return NULL;
    }
    Py_DECREF(zero);
  }

  PyObject *key = NULL;
  PyObject *val = NULL;
  Py_ssize_t pos = 0;
  while (PyDict_Next(edge_map, &pos, &key, &val)) {
    Py_ssize_t u_py = 0, v_py = 0;
    if (!PyTuple_Check(key) || !PyArg_ParseTuple(key, "nn", &u_py, &v_py)) {
      goto fail;
    }
    if (!PyObject_TypeCheck(val, &BpathProfileType)) {
      PyErr_SetString(PyExc_TypeError,
                      "bpath_nx: edge profile values must be BpathProfile");
      goto fail;
    }
    if (u_py < 0 || v_py < 0 || (uint64_t)u_py >= (uint64_t)n ||
        (uint64_t)v_py >= (uint64_t)n) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_nx: edge profile endpoint out of range");
      goto fail;
    }

    PyObject *slot_obj = PyDict_GetItemWithError(seen, val);
    int32_t slot = -1;
    if (slot_obj) {
      slot = (int32_t)PyLong_AsLong(slot_obj);
    } else if (PyErr_Occurred()) {
      goto fail;
    } else {
      if (num_prof == prof_cap) {
        prof_cap *= 2;
        BpathProfileObject **tmp = (BpathProfileObject **)realloc(
            profiles, prof_cap * sizeof(BpathProfileObject *));
        if (!tmp) {
          PyErr_NoMemory();
          goto fail;
        }
        profiles = tmp;
      }
      slot = (int32_t)num_prof;
      Py_INCREF(val);
      profiles[num_prof++] = (BpathProfileObject *)val;
      PyObject *so = PyLong_FromLong((long)slot);
      if (!so || PyDict_SetItem(seen, val, so) < 0) {
        Py_XDECREF(so);
        goto fail;
      }
      Py_DECREF(so);
    }

    node_t u = (node_t)u_py;
    node_t v = (node_t)v_py;
    for (node_t ei = csr->g.offset[u]; ei < csr->g.offset[u + 1u]; ++ei) {
      if (csr->g.edges[ei].v == v) {
        arc_prof_idx[ei] = slot;
      }
    }
  }
  Py_DECREF(seen);

  BpathProfileSetObject *self =
      (BpathProfileSetObject *)type->tp_alloc(type, 0);
  if (!self) {
    for (size_t i = 0; i < num_prof; ++i) {
      Py_DECREF(profiles[i]);
    }
    free(profiles);
    free(arc_prof_idx);
    return NULL;
  }
  Py_INCREF(csr);
  self->csr = csr;
  self->profiles = profiles;
  self->num_profiles = num_prof;
  self->arc_prof_idx = arc_prof_idx;
  self->m = m;
  return (PyObject *)self;

fail:
  Py_DECREF(seen);
  for (size_t i = 0; i < num_prof; ++i) {
    Py_DECREF(profiles[i]);
  }
  free(profiles);
  free(arc_prof_idx);
  return NULL;
}

static PyMethodDef BpathProfileSet_methods[] = {
    {"build", (PyCFunction)BpathProfileSet_build, METH_VARARGS | METH_CLASS,
     "Bind per-edge BpathProfile objects to CSR arc indices for GIL-free C99 FIFO routing."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathProfileSetType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathProfileSet",
    .tp_basicsize = sizeof(BpathProfileSetObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathProfileSet_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Arc-indexed FIFO travel-time profile table bound to a BpathCsr.",
    .tp_methods = BpathProfileSet_methods,
};

// ============================================================================
// BpathCompactCsrObject (v0.2 Continental 8 B/arc float32 Compact Mode)
// ============================================================================

static void BpathCompactCsr_dealloc(BpathCompactCsrObject *self) {
  bpath_compact_graph_free(&self->g);
  if (self->ws) {
    bpath_compact_workspace_destroy(self->ws);
    self->ws = NULL;
  }
  free(self->buf);
  self->buf = NULL;
  free(self->path_buf);
  self->path_buf = NULL;
  if (self->lock) {
    PyThread_free_lock(self->lock);
    self->lock = NULL;
  }
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int compact_acquire_scratch(BpathCompactCsrObject *self,
                                   bpath_compact_workspace **out_ws,
                                   bpath_compact_entry **out_buf,
                                   uint32_t **out_pbuf) {
  bpath_compact_workspace *ws = NULL;
  bpath_compact_entry *buf = NULL;
  uint32_t *pbuf = NULL;

  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  ws = self->ws;
  buf = self->buf;
  pbuf = self->path_buf;
  self->ws = NULL;
  self->buf = NULL;
  self->path_buf = NULL;
  PyThread_release_lock(self->lock);

  const uint32_t n = self->g.n;
  if (ws != NULL && (n == 0 || (buf != NULL && pbuf != NULL))) {
    *out_ws = ws;
    if (out_buf) {
      *out_buf = buf;
    }
    if (out_pbuf) {
      *out_pbuf = pbuf;
    }
    return 0;
  }

  if (ws == NULL) {
    ws = bpath_compact_workspace_create();
  }
  if (n > 0 && buf == NULL) {
    buf = (bpath_compact_entry *)malloc((size_t)n * sizeof(bpath_compact_entry));
  }
  if (n > 0 && pbuf == NULL) {
    pbuf = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
  }
  if (ws == NULL || (n > 0 && (buf == NULL || pbuf == NULL))) {
    if (ws) {
      bpath_compact_workspace_destroy(ws);
    }
    free(buf);
    free(pbuf);
    PyErr_NoMemory();
    return -1;
  }
  *out_ws = ws;
  if (out_buf) {
    *out_buf = buf;
  }
  if (out_pbuf) {
    *out_pbuf = pbuf;
  }
  return 0;
}

static void compact_release_scratch(BpathCompactCsrObject *self,
                                    bpath_compact_workspace *ws,
                                    bpath_compact_entry *buf, uint32_t *pbuf) {
  PyThread_acquire_lock(self->lock, WAIT_LOCK);
  if (self->ws == NULL) {
    self->ws = ws;
    self->buf = buf;
    self->path_buf = pbuf;
    ws = NULL;
    buf = NULL;
    pbuf = NULL;
  }
  PyThread_release_lock(self->lock);

  if (ws != NULL) {
    bpath_compact_workspace_destroy(ws);
  }
  free(buf);
  free(pbuf);
}

static PyObject *compact_alloc_from_graph(PyTypeObject *type,
                                          bpath_compact_graph *cg) {
  BpathCompactCsrObject *self =
      (BpathCompactCsrObject *)type->tp_alloc(type, 0);
  if (!self) {
    bpath_compact_graph_free(cg);
    return NULL;
  }
  self->g = *cg;
  memset(cg, 0, sizeof(*cg));
  const uint32_t n = self->g.n;
  self->lock = PyThread_allocate_lock();
  self->ws = bpath_compact_workspace_create();
  self->buf = (n > 0) ? (bpath_compact_entry *)malloc(
                            (size_t)n * sizeof(bpath_compact_entry))
                      : NULL;
  self->path_buf =
      (n > 0) ? (uint32_t *)malloc((size_t)n * sizeof(uint32_t)) : NULL;
  if (!self->lock || !self->ws || (n > 0 && (!self->buf || !self->path_buf))) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

// BpathCompactCsr.from_csr(csr) -> BpathCompactCsr
static PyObject *BpathCompactCsr_from_csr(PyTypeObject *type, PyObject *args) {
  BpathCsrObject *csr = NULL;
  if (!PyArg_ParseTuple(args, "O!", &BpathCsrType, &csr)) {
    return NULL;
  }
  bpath_compact_graph cg;
  memset(&cg, 0, sizeof(cg));
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_compact_graph_from_csr(&csr->g, &cg);
  Py_END_ALLOW_THREADS
  if (st != BPATH_OK) {
    return raise_bpath_error(st);
  }
  return compact_alloc_from_graph(type, &cg);
}

// BpathCompactCsr.from_nx_adj(adj_map, nodes_list, node_to_idx, weight_key, default_w=1.0)
// Builds compact 8 B/arc graph directly without retaining a full double CSR.
static PyObject *BpathCompactCsr_from_nx_adj(PyTypeObject *type,
                                             PyObject *args) {
  PyObject *tmp_csr = BpathCsr_from_nx_adj(&BpathCsrType, args);
  if (!tmp_csr) {
    return NULL;
  }
  bpath_compact_graph cg;
  memset(&cg, 0, sizeof(cg));
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_compact_graph_from_csr(&((BpathCsrObject *)tmp_csr)->g, &cg);
  Py_END_ALLOW_THREADS
  Py_DECREF(tmp_csr);
  if (st != BPATH_OK) {
    return raise_bpath_error(st);
  }
  return compact_alloc_from_graph(type, &cg);
}

static PyObject *BpathCompactCsr_shortest_path_p2p(BpathCompactCsrObject *self,
                                                   PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t src_py = 0, tgt_py = 0;
  int return_path = 1;
  if (!PyArg_ParseTuple(args, "O!nn|p", &PyList_Type, &nodes_list, &src_py,
                        &tgt_py, &return_path)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, (node_t)self->g.n) < 0) {
    return NULL;
  }
  if (src_py < 0 || tgt_py < 0 || (uint64_t)src_py >= (uint64_t)self->g.n ||
      (uint64_t)tgt_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source or target out of range");
    return NULL;
  }

  bpath_compact_workspace *ws = NULL;
  bpath_compact_entry *buf = NULL;
  uint32_t *pbuf = NULL;
  if (compact_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    return NULL;
  }

  bpath_compact_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_compact(ws, &self->g, (uint32_t)src_py,
                                   (uint32_t)tgt_py, return_path ? pbuf : NULL,
                                   return_path ? self->g.n : 0u, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    compact_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }
  if (!pres.found) {
    compact_release_scratch(self, ws, buf, pbuf);
    Py_RETURN_NONE;
  }
  if (!return_path) {
    compact_release_scratch(self, ws, buf, pbuf);
    return PyFloat_FromDouble((double)pres.dist);
  }
  PyObject *plist = build_path_list_u32(nodes_list, pbuf, pres.path_len);
  compact_release_scratch(self, ws, buf, pbuf);
  if (!plist) {
    return NULL;
  }
  return Py_BuildValue("(dN)", (double)pres.dist, plist);
}

// compact.driving_distance(nodes_list, seeds_seq, budget=None) -> dict[Node, float]
static PyObject *BpathCompactCsr_driving_distance(BpathCompactCsrObject *self,
                                                  PyObject *args) {
  PyObject *nodes_list = NULL;
  PyObject *seeds_obj = NULL;
  PyObject *budget_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O!O|O", &PyList_Type, &nodes_list, &seeds_obj,
                        &budget_obj)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, (node_t)self->g.n) < 0) {
    return NULL;
  }

  float budget = (float)INFINITY;
  if (budget_obj != Py_None) {
    double b = PyFloat_AsDouble(budget_obj);
    if (b == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(b)) {
      PyErr_SetString(PyExc_ValueError, "bpath_nx: budget must not be NaN");
      return NULL;
    }
    budget = isinf(b) ? (b < 0.0 ? -(float)INFINITY : (float)INFINITY) : (float)b;
  }

  node_t *seeds = NULL;
  node_t n_seeds = 0;
  if (parse_node_seq(seeds_obj, (node_t)self->g.n, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds == 0) {
    free(seeds);
    return PyDict_New();
  }

  bpath_compact_workspace *ws = NULL;
  bpath_compact_entry *buf = NULL;
  uint32_t *pbuf = NULL;
  if (compact_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    free(seeds);
    return NULL;
  }

  uint32_t n_settled = 0;
  bpath_result res;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_driving_distance_compact(ws, &self->g, (const uint32_t *)seeds,
                                      (uint32_t)n_seeds, budget, buf, self->g.n,
                                      &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  if (st != BPATH_OK) {
    compact_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }

  PyObject *out = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!out) {
    compact_release_scratch(self, ws, buf, pbuf);
    return NULL;
  }
  for (uint32_t i = 0; i < n_settled; ++i) {
    PyObject *key = PyList_GET_ITEM(nodes_list, (Py_ssize_t)buf[i].v);
    PyObject *val = PyFloat_FromDouble((double)buf[i].d);
    if (!val || PyDict_SetItem(out, key, val) < 0) {
      Py_XDECREF(val);
      Py_DECREF(out);
      compact_release_scratch(self, ws, buf, pbuf);
      return NULL;
    }
    Py_DECREF(val);
  }
  compact_release_scratch(self, ws, buf, pbuf);
  return out;
}

// compact.voronoi(nodes_list, seeds_seq, max_cost=None) -> (nearest_dict, dist_dict)
static PyObject *BpathCompactCsr_voronoi(BpathCompactCsrObject *self,
                                         PyObject *args) {
  PyObject *nodes_list = NULL;
  PyObject *seeds_obj = NULL;
  PyObject *cutoff_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O!O|O", &PyList_Type, &nodes_list, &seeds_obj,
                        &cutoff_obj)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, (node_t)self->g.n) < 0) {
    return NULL;
  }

  float max_cost = (float)INFINITY;
  if (cutoff_obj != Py_None) {
    double c = PyFloat_AsDouble(cutoff_obj);
    if (c == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (isnan(c) || c < 0.0) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_nx: max_cost must be non-negative (or None)");
      return NULL;
    }
    max_cost = isinf(c) ? (float)INFINITY : (float)c;
  }

  node_t *seeds = NULL;
  node_t n_seeds = 0;
  if (parse_node_seq(seeds_obj, (node_t)self->g.n, &seeds, &n_seeds) < 0) {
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

  bpath_compact_workspace *ws = NULL;
  bpath_compact_entry *buf = NULL;
  uint32_t *pbuf = NULL;
  if (compact_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    free(seeds);
    return NULL;
  }

  uint32_t n_settled = 0;
  bpath_result res;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_voronoi_compact(ws, &self->g, (const uint32_t *)seeds,
                             (uint32_t)n_seeds, max_cost, buf, self->g.n,
                             &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  if (st != BPATH_OK) {
    compact_release_scratch(self, ws, buf, pbuf);
    return raise_bpath_error(st);
  }

  PyObject *nearest = _PyDict_NewPresized((Py_ssize_t)n_settled);
  PyObject *dists = _PyDict_NewPresized((Py_ssize_t)n_settled);
  if (!nearest || !dists) {
    Py_XDECREF(nearest);
    Py_XDECREF(dists);
    compact_release_scratch(self, ws, buf, pbuf);
    return NULL;
  }
  for (uint32_t i = 0; i < n_settled; ++i) {
    PyObject *v_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)buf[i].v);
    uint32_t r = buf[i].root < self->g.n ? buf[i].root : buf[i].v;
    PyObject *r_obj = PyList_GET_ITEM(nodes_list, (Py_ssize_t)r);
    PyObject *d_obj = PyFloat_FromDouble((double)buf[i].d);
    if (!d_obj || PyDict_SetItem(nearest, v_obj, r_obj) < 0 ||
        PyDict_SetItem(dists, v_obj, d_obj) < 0) {
      Py_XDECREF(d_obj);
      Py_DECREF(nearest);
      Py_DECREF(dists);
      compact_release_scratch(self, ws, buf, pbuf);
      return NULL;
    }
    Py_DECREF(d_obj);
  }
  compact_release_scratch(self, ws, buf, pbuf);
  return Py_BuildValue("(NN)", nearest, dists);
}

// compact.sssp(nodes_list, src_idx) -> dict[Node, float]
static PyObject *BpathCompactCsr_sssp(BpathCompactCsrObject *self,
                                      PyObject *args) {
  PyObject *nodes_list = NULL;
  Py_ssize_t src_py = 0;
  if (!PyArg_ParseTuple(args, "O!n", &PyList_Type, &nodes_list, &src_py)) {
    return NULL;
  }
  if (check_nodes_list(nodes_list, (node_t)self->g.n) < 0) {
    return NULL;
  }
  if (src_py < 0 || (uint64_t)src_py >= (uint64_t)self->g.n) {
    PyErr_SetString(PyExc_ValueError, "bpath_nx: source out of range");
    return NULL;
  }

  const uint32_t n = self->g.n;
  float *dist_out = (float *)malloc((size_t)n * sizeof(float));
  if (!dist_out) {
    return PyErr_NoMemory();
  }

  bpath_compact_workspace *ws = NULL;
  bpath_compact_entry *buf = NULL;
  uint32_t *pbuf = NULL;
  if (compact_acquire_scratch(self, &ws, &buf, &pbuf) < 0) {
    free(dist_out);
    return NULL;
  }

  bpath_result res;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_sssp_compact(ws, &self->g, (uint32_t)src_py, dist_out, NULL, &res);
  Py_END_ALLOW_THREADS

  compact_release_scratch(self, ws, buf, pbuf);
  if (st != BPATH_OK) {
    free(dist_out);
    return raise_bpath_error(st);
  }

  PyObject *out = _PyDict_NewPresized((Py_ssize_t)res.settled_count);
  if (!out) {
    free(dist_out);
    return NULL;
  }
  for (uint32_t v = 0; v < n; ++v) {
    if (isfinite(dist_out[v])) {
      PyObject *key = PyList_GET_ITEM(nodes_list, (Py_ssize_t)v);
      PyObject *val = PyFloat_FromDouble((double)dist_out[v]);
      if (!val || PyDict_SetItem(out, key, val) < 0) {
        Py_XDECREF(val);
        Py_DECREF(out);
        free(dist_out);
        return NULL;
      }
      Py_DECREF(val);
    }
  }
  free(dist_out);
  return out;
}

static PyObject *BpathCompactCsr_memory_bytes(BpathCompactCsrObject *self,
                                              PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromSize_t(bpath_compact_graph_memory_bytes(&self->g));
}

static PyObject *BpathCompactCsr_num_nodes(BpathCompactCsrObject *self,
                                           PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.n);
}

static PyObject *BpathCompactCsr_num_arcs(BpathCompactCsrObject *self,
                                          PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.m);
}

static PyMethodDef BpathCompactCsr_methods[] = {
    {"from_csr", (PyCFunction)BpathCompactCsr_from_csr,
     METH_VARARGS | METH_CLASS,
     "Convert an existing BpathCsr into a 50%-RAM 8 B/arc float32 compact graph."},
    {"from_nx_adj", (PyCFunction)BpathCompactCsr_from_nx_adj,
     METH_VARARGS | METH_CLASS,
     "Build a 50%-RAM 8 B/arc float32 compact graph directly from NetworkX G._adj."},
    {"shortest_path_p2p", (PyCFunction)BpathCompactCsr_shortest_path_p2p,
     METH_VARARGS,
     "Run compact float32 point-to-point shortest path (GIL released)."},
    {"driving_distance", (PyCFunction)BpathCompactCsr_driving_distance,
     METH_VARARGS,
     "Run sublinear bounded multi-source driving-distance query in compact mode."},
    {"voronoi", (PyCFunction)BpathCompactCsr_voronoi, METH_VARARGS,
     "Run multi-source Voronoi catchment partitioning in compact float32 mode."},
    {"sssp", (PyCFunction)BpathCompactCsr_sssp, METH_VARARGS,
     "Run dense single-source shortest path lengths in compact float32 mode."},
    {"memory_bytes", (PyCFunction)BpathCompactCsr_memory_bytes, METH_NOARGS,
     "Return compact CSR graph memory footprint in bytes."},
    {"num_nodes", (PyCFunction)BpathCompactCsr_num_nodes, METH_NOARGS,
     "Return vertex count."},
    {"num_arcs", (PyCFunction)BpathCompactCsr_num_arcs, METH_NOARGS,
     "Return directed arc count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BpathCompactCsrType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_nx._bpath_ext.BpathCompactCsr",
    .tp_basicsize = sizeof(BpathCompactCsrObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)BpathCompactCsr_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Continental 8 B/arc 32-bit float compact graph + thread-safe workspace.",
    .tp_methods = BpathCompactCsr_methods,
};

// ============================================================================
// Module-level SIMD introspection & initialization
// ============================================================================

static PyObject *mod_detected_kernel(PyObject *Py_UNUSED(self),
                                     PyObject *Py_UNUSED(ignored)) {
  return PyUnicode_FromString(bpath_kernel_str(bpath_detected_kernel()));
}

static PyObject *mod_supported_kernels(PyObject *Py_UNUSED(self),
                                       PyObject *Py_UNUSED(ignored)) {
  PyObject *out = PyList_New(0);
  if (!out) {
    return NULL;
  }
  for (uint8_t k = BPATH_K_SCALAR; k <= BPATH_K_AVX512; ++k) {
    if (bpath_kernel_is_supported(k)) {
      PyObject *s = PyUnicode_FromString(bpath_kernel_str(k));
      if (!s || PyList_Append(out, s) < 0) {
        Py_XDECREF(s);
        Py_DECREF(out);
        return NULL;
      }
      Py_DECREF(s);
    }
  }
  return out;
}

static PyMethodDef bpath_ext_methods[] = {
    {"detected_kernel", (PyCFunction)mod_detected_kernel, METH_NOARGS,
     "Return runtime-detected highest supported SIMD kernel tier string."},
    {"supported_kernels", (PyCFunction)mod_supported_kernels, METH_NOARGS,
     "Return list of all SIMD kernel tiers supported on the current CPU."},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef bpath_ext_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_bpath_ext",
    .m_doc = "C99 CPython extension wrapping bpath v0.2 (Dial2 SWAR + Radix16 SIMD + ALT/Bi-ALT + Road Routing + Compact f32).",
    .m_size = -1,
    .m_methods = bpath_ext_methods,
};

static int add_type(PyObject *m, const char *name, PyTypeObject *tp) {
  if (PyType_Ready(tp) < 0) {
    return -1;
  }
  Py_INCREF(tp);
  if (PyModule_AddObject(m, name, (PyObject *)tp) < 0) {
    Py_DECREF(tp);
    return -1;
  }
  return 0;
}

PyMODINIT_FUNC PyInit__bpath_ext(void) {
  PyObject *m = PyModule_Create(&bpath_ext_module);
  if (!m) {
    return NULL;
  }
  if (add_type(m, "BpathCsr", &BpathCsrType) < 0 ||
      add_type(m, "BpathLandmarks", &BpathLandmarksType) < 0 ||
      add_type(m, "BpathTurnTable", &BpathTurnTableType) < 0 ||
      add_type(m, "BpathProfile", &BpathProfileType) < 0 ||
      add_type(m, "BpathProfileSet", &BpathProfileSetType) < 0 ||
      add_type(m, "BpathCompactCsr", &BpathCompactCsrType) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
