# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Private Vulnerability Reporting](https://github.com/danalec/bpath-nx/security/advisories/new).

## Memory Safety Notes

- `_bpath_ext.c` validates all vertex bounds and edge weights before CSR construction, rejecting negative, `NaN`, and infinite weights cleanly with Python `ValueError`.
- The GIL is released strictly during C99 `bpath_query_sparse_ws` computation after all Python objects have been parsed into C arrays, and reacquired before building Python result dicts/lists.
