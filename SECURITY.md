# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes       |
| `0.1.x` | Security fixes only |

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Private Vulnerability Reporting](https://github.com/danalec/bpath-nx/security/advisories/new).

## Memory Safety Notes

- `_bpath_ext.c` validates `nodes_list` lengths, vertex index bounds (`Py_ssize_t`), arc counts, turn rules, FIFO profile monotonicity (`slope >= -1.0`), and edge weights before CSR construction and query execution, rejecting negative, `NaN`, and infinite weights cleanly with Python `ValueError` (while treating explicit `None` edge weights as hidden edges per NetworkX semantics).
- The GIL is released strictly during pure-C99 solver execution (`bpath_query_sparse_ws`, `bpath_shortest_path_ws`, `bpath_shortest_path_bidirectional_ws`, `bpath_landmarks_build_ws`, `bpath_shortest_path_alt_ws`, `bpath_shortest_path_bidirectional_alt_ws`, `bpath_shortest_path_with_turns_ws`, `bpath_shortest_path_time_dependent_ws`, and all `bpath_*_compact` solvers) after all Python objects have been parsed into C arrays, and reacquired before building Python result objects.
- Both `BpathCsr` and `BpathCompactCsr` protect their reusable workspace and buffer scratch pairs via a `PyThread_type_lock` checkout pattern (and lazy thread-safe `bpath_bi_graph` transpose initialization), allocating isolated scratch storage automatically for concurrent or re-entrant calls so multi-threaded queries never race on shared workspace memory.
