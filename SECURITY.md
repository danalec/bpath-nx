# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Private Vulnerability Reporting](https://github.com/danalec/bpath-nx/security/advisories/new).

## Memory Safety Notes

- `_bpath_ext.c` validates `nodes_list` lengths, vertex index bounds (`Py_ssize_t`), arc counts, and edge weights before CSR construction and query execution, rejecting negative, `NaN`, and infinite weights cleanly with Python `ValueError` (while treating explicit `None` edge weights as hidden edges per NetworkX semantics).
- The GIL is released strictly during C99 `bpath_query_sparse_ws` computation after all Python objects have been parsed into C arrays, and reacquired before building Python result dicts/lists.
- Each `BpathCsr` instance protects its reusable `(bpath_workspace, bpath_entry[])` scratch buffer via a `PyThread_type_lock` checkout pattern, allocating an isolated scratch pair automatically for concurrent or re-entrant calls so multi-threaded queries never race on shared workspace memory.
