# cu2sycl benchmark — backend `modal`

- Generated: 2026-11-16T04:33:04  
- Device: NVIDIA L4, 8.9, 620.70.06, 23034 MiB, 2040 MHz  
- Repeats: 5 process runs per variant; TIME_MS = median of the per-process in-program medians (each program: 2 warm-up + 10 timed iterations)  
- Scale: 1 (manifest default)  
- Speedup = t(baseline) / t(variant); > 1 means the variant is faster than the baseline.

## Summary

| variant | translated | compiles | PASS | geomean vs handwritten (n) | geomean vs cuda (n) | mean translate s | diagnostics | LOC | helper refs | helper #includes |
|---|---|---|---|---|---|---|---|---|---|---|
| `cuda` | 12/12 | 12/12 | 12/12 | 1.13x (12) | 1.00x | – | – | 1576 | 0 | 0 |
| `cu2sycl` | 12/12 | 12/12 | 12/12 | 1.08x (12) | 0.95x (12) | 0.26 | 1 | 1734 | 186 | 12 |
| `cu2sycl-fast` | 12/12 | 12/12 | 12/12 | 1.08x (12) | 0.96x (12) | 0.29 | 1 | 1734 | 183 | 12 |
| `syclomatic` | 12/12 | 12/12 | 12/12 | 1.04x (12) | 0.92x (12) | 2.00 | 101 | 2054 | 184 | 12 |
| `handwritten` | 12/12 | 12/12 | 12/12 | 1.00x | 0.88x (12) | – | – | 1318 | 0 | 0 |

## TIME_MS matrix (median ms; ✗ = no PASS)

| kernel | `cuda` | `cu2sycl` | `cu2sycl-fast` | `syclomatic` | `handwritten` |
|---|---|---|---|---|---|
| vector_add | 1.673 (1.02x hw) | 1.682 (1.02x hw, 0.99x cuda) | 1.680 (1.02x hw, 1.00x cuda) | 1.723 (0.99x hw, 0.97x cuda) | 1.709 (0.98x cuda) |
| saxpy_streams | 10.845 (1.15x hw) | 13.942 (0.89x hw, 0.78x cuda) | 13.247 (0.94x hw, 0.82x cuda) | 13.508 (0.92x hw, 0.80x cuda) | 12.452 (0.87x cuda) |
| reduction | 1.042 (1.01x hw) | 1.047 (1.00x hw, 1.00x cuda) | 1.048 (1.00x hw, 0.99x cuda) | 1.094 (0.96x hw, 0.95x cuda) | 1.048 (0.99x cuda) |
| matmul_tiled | 7.924 (1.38x hw) | 10.888 (1.00x hw, 0.73x cuda) | 10.916 (1.00x hw, 0.73x cuda) | 10.940 (1.00x hw, 0.72x cuda) | 10.925 (0.73x cuda) |
| transpose | 2.359 (1.00x hw) | 2.363 (1.00x hw, 1.00x cuda) | 2.389 (0.99x hw, 0.99x cuda) | 2.415 (0.98x hw, 0.98x cuda) | 2.371 (1.00x cuda) |
| histogram | 1.092 (1.01x hw) | 1.097 (1.00x hw, 1.00x cuda) | 1.097 (1.00x hw, 1.00x cuda) | 1.162 (0.94x hw, 0.94x cuda) | 1.097 (0.99x cuda) |
| stencil2d | 11.451 (1.00x hw) | 11.466 (1.00x hw, 1.00x cuda) | 11.468 (1.00x hw, 1.00x cuda) | 11.504 (1.00x hw, 1.00x cuda) | 11.460 (1.00x cuda) |
| softmax_rows | 0.575 (1.02x hw) | 0.582 (1.01x hw, 0.99x cuda) | 0.581 (1.01x hw, 0.99x cuda) | 0.654 (0.90x hw, 0.88x cuda) | 0.587 (0.98x cuda) |
| nbody | 0.741 (1.44x hw) | 0.762 (1.40x hw, 0.97x cuda) | 0.762 (1.40x hw, 0.97x cuda) | 0.816 (1.31x hw, 0.91x cuda) | 1.070 (0.69x cuda) |
| scan | 4.569 (1.00x hw) | 4.578 (1.00x hw, 1.00x cuda) | 4.573 (1.00x hw, 1.00x cuda) | 4.638 (0.99x hw, 0.98x cuda) | 4.572 (1.00x cuda) |
| spmv_csr | 1.121 (1.01x hw) | 1.104 (1.03x hw, 1.02x cuda) | 1.067 (1.06x hw, 1.05x cuda) | 1.106 (1.03x hw, 1.01x cuda) | 1.134 (0.99x cuda) |
| atomics_misc | 1.770 (1.82x hw) | 1.778 (1.81x hw, 1.00x cuda) | 1.779 (1.81x hw, 0.99x cuda) | 1.843 (1.75x hw, 0.96x cuda) | 3.227 (0.55x cuda) |

## Per-kernel details

| kernel | variant | translate s | diags | compiles | PASS | TIME_MS | vs hw | vs cuda | LOC | helper refs | helper inc | first error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_add | `cuda` | – | – | yes | yes | 1.673 | 1.02x | 1.00x | 101 | 0 | 0 |  |
| vector_add | `cu2sycl` | 0.22 | 0 | yes | yes | 1.682 | 1.02x | 0.99x | 111 | 14 | 1 |  |
| vector_add | `cu2sycl-fast` | 0.23 | 0 | yes | yes | 1.680 | 1.02x | 1.00x | 111 | 14 | 1 |  |
| vector_add | `syclomatic` | 1.94 | 5 | yes | yes | 1.723 | 0.99x | 0.97x | 128 | 13 | 1 |  |
| vector_add | `handwritten` | – | – | yes | yes | 1.709 | 1.00x | 0.98x | 76 | 0 | 0 |  |
| saxpy_streams | `cuda` | – | – | yes | yes | 10.845 | 1.15x | 1.00x | 116 | 0 | 0 |  |
| saxpy_streams | `cu2sycl` | 0.23 | 0 | yes | yes | 13.942 | 0.89x | 0.78x | 121 | 18 | 1 |  |
| saxpy_streams | `cu2sycl-fast` | 0.22 | 0 | yes | yes | 13.247 | 0.94x | 0.82x | 121 | 18 | 1 |  |
| saxpy_streams | `syclomatic` | 2.01 | 7 | yes | yes | 13.508 | 0.92x | 0.80x | 141 | 13 | 1 |  |
| saxpy_streams | `handwritten` | – | – | yes | yes | 12.452 | 1.00x | 0.87x | 100 | 0 | 0 |  |
| reduction | `cuda` | – | – | yes | yes | 1.042 | 1.01x | 1.00x | 110 | 0 | 0 |  |
| reduction | `cu2sycl` | 0.22 | 0 | yes | yes | 1.047 | 1.00x | 1.00x | 125 | 13 | 1 |  |
| reduction | `cu2sycl-fast` | 0.24 | 0 | yes | yes | 1.048 | 1.00x | 0.99x | 125 | 12 | 1 |  |
| reduction | `syclomatic` | 2.07 | 6 | yes | yes | 1.094 | 0.96x | 0.95x | 144 | 14 | 1 |  |
| reduction | `handwritten` | – | – | yes | yes | 1.048 | 1.00x | 0.99x | 80 | 0 | 0 |  |
| matmul_tiled | `cuda` | – | – | yes | yes | 7.924 | 1.38x | 1.00x | 108 | 0 | 0 |  |
| matmul_tiled | `cu2sycl` | 0.23 | 0 | yes | yes | 10.888 | 1.00x | 0.73x | 132 | 12 | 1 |  |
| matmul_tiled | `cu2sycl-fast` | 0.22 | 0 | yes | yes | 10.916 | 1.00x | 0.73x | 132 | 12 | 1 |  |
| matmul_tiled | `syclomatic` | 2.05 | 17 | yes | yes | 10.940 | 1.00x | 0.72x | 139 | 13 | 1 |  |
| matmul_tiled | `handwritten` | – | – | yes | yes | 10.925 | 1.00x | 0.73x | 96 | 0 | 0 |  |
| transpose | `cuda` | – | – | yes | yes | 2.359 | 1.00x | 1.00x | 94 | 0 | 0 |  |
| transpose | `cu2sycl` | 0.25 | 0 | yes | yes | 2.363 | 1.00x | 1.00x | 109 | 12 | 1 |  |
| transpose | `cu2sycl-fast` | 0.29 | 0 | yes | yes | 2.389 | 0.99x | 0.99x | 109 | 12 | 1 |  |
| transpose | `syclomatic` | 1.90 | 11 | yes | yes | 2.415 | 0.98x | 0.98x | 124 | 12 | 1 |  |
| transpose | `handwritten` | – | – | yes | yes | 2.371 | 1.00x | 1.00x | 88 | 0 | 0 |  |
| histogram | `cuda` | – | – | yes | yes | 1.092 | 1.01x | 1.00x | 113 | 0 | 0 |  |
| histogram | `cu2sycl` | 0.24 | 0 | yes | yes | 1.097 | 1.00x | 1.00x | 123 | 19 | 1 |  |
| histogram | `cu2sycl-fast` | 0.32 | 0 | yes | yes | 1.097 | 1.00x | 1.00x | 123 | 19 | 1 |  |
| histogram | `syclomatic` | 2.06 | 8 | yes | yes | 1.162 | 0.94x | 0.94x | 149 | 19 | 1 |  |
| histogram | `handwritten` | – | – | yes | yes | 1.097 | 1.00x | 0.99x | 99 | 0 | 0 |  |
| stencil2d | `cuda` | – | – | yes | yes | 11.451 | 1.00x | 1.00x | 125 | 0 | 0 |  |
| stencil2d | `cu2sycl` | 0.33 | 0 | yes | yes | 11.466 | 1.00x | 1.00x | 134 | 14 | 1 |  |
| stencil2d | `cu2sycl-fast` | 0.50 | 0 | yes | yes | 11.468 | 1.00x | 1.00x | 134 | 14 | 1 |  |
| stencil2d | `syclomatic` | 1.93 | 6 | yes | yes | 11.504 | 1.00x | 1.00x | 151 | 16 | 1 |  |
| stencil2d | `handwritten` | – | – | yes | yes | 11.460 | 1.00x | 1.00x | 109 | 0 | 0 |  |
| softmax_rows | `cuda` | – | – | yes | yes | 0.575 | 1.02x | 1.00x | 117 | 0 | 0 |  |
| softmax_rows | `cu2sycl` | 0.41 | 0 | yes | yes | 0.582 | 1.01x | 0.99x | 127 | 12 | 1 |  |
| softmax_rows | `cu2sycl-fast` | 0.32 | 0 | yes | yes | 0.581 | 1.01x | 0.99x | 127 | 12 | 1 |  |
| softmax_rows | `syclomatic` | 1.86 | 5 | yes | yes | 0.654 | 0.90x | 0.88x | 169 | 12 | 1 |  |
| softmax_rows | `handwritten` | – | – | yes | yes | 0.587 | 1.00x | 0.98x | 94 | 0 | 0 |  |
| nbody | `cuda` | – | – | yes | yes | 0.741 | 1.44x | 1.00x | 155 | 0 | 0 |  |
| nbody | `cu2sycl` | 0.23 | 0 | yes | yes | 0.762 | 1.40x | 0.97x | 171 | 15 | 1 |  |
| nbody | `cu2sycl-fast` | 0.24 | 0 | yes | yes | 0.762 | 1.40x | 0.97x | 171 | 15 | 1 |  |
| nbody | `syclomatic` | 2.11 | 10 | yes | yes | 0.816 | 1.31x | 0.91x | 208 | 12 | 1 |  |
| nbody | `handwritten` | – | – | yes | yes | 1.070 | 1.00x | 0.69x | 145 | 0 | 0 |  |
| scan | `cuda` | – | – | yes | yes | 4.569 | 1.00x | 1.00x | 173 | 0 | 0 |  |
| scan | `cu2sycl` | 0.23 | 0 | yes | yes | 4.578 | 1.00x | 1.00x | 194 | 14 | 1 |  |
| scan | `cu2sycl-fast` | 0.24 | 0 | yes | yes | 4.573 | 1.00x | 1.00x | 194 | 13 | 1 |  |
| scan | `syclomatic` | 2.02 | 11 | yes | yes | 4.638 | 0.99x | 0.98x | 233 | 14 | 1 |  |
| scan | `handwritten` | – | – | yes | yes | 4.572 | 1.00x | 1.00x | 136 | 0 | 0 |  |
| spmv_csr | `cuda` | – | – | yes | yes | 1.121 | 1.01x | 1.00x | 121 | 0 | 0 |  |
| spmv_csr | `cu2sycl` | 0.23 | 0 | yes | yes | 1.104 | 1.03x | 1.02x | 131 | 14 | 1 |  |
| spmv_csr | `cu2sycl-fast` | 0.26 | 0 | yes | yes | 1.067 | 1.06x | 1.05x | 131 | 13 | 1 |  |
| spmv_csr | `syclomatic` | 1.96 | 8 | yes | yes | 1.106 | 1.03x | 1.01x | 154 | 14 | 1 |  |
| spmv_csr | `handwritten` | – | – | yes | yes | 1.134 | 1.00x | 0.99x | 108 | 0 | 0 |  |
| atomics_misc | `cuda` | – | – | yes | yes | 1.770 | 1.82x | 1.00x | 243 | 0 | 0 |  |
| atomics_misc | `cu2sycl` | 0.28 | 1 | yes | yes | 1.778 | 1.81x | 1.00x | 256 | 29 | 1 |  |
| atomics_misc | `cu2sycl-fast` | 0.35 | 1 | yes | yes | 1.779 | 1.81x | 0.99x | 256 | 29 | 1 |  |
| atomics_misc | `syclomatic` | 2.11 | 7 | yes | yes | 1.843 | 1.75x | 0.96x | 314 | 32 | 1 |  |
| atomics_misc | `handwritten` | – | – | yes | yes | 3.227 | 1.00x | 0.55x | 187 | 0 | 0 |  |

Notes: LOC = non-blank, non-comment lines of the single generated/compiled source file (helper headers `cu2sycl/runtime.hpp` and `dpct/*.hpp` are not counted). Helper refs = `dpct::` + `cu2sycl::` tokens outside comments. Translate time = wall time of the translator process (cu2sycl: host Python subprocess; c2s: inside the build machine). Diagnostics: cu2sycl = entries in `--report` JSON; c2s = `DPCT1xxx` warnings in its output.
