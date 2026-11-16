# cu2sycl benchmark — backend `modal`

- Generated: 2026-11-15T21:15:24  
- Device: NVIDIA L4, 8.9, 610.57.04, 23034 MiB, 2040 MHz  
- Repeats: 5 process runs per variant; TIME_MS = median of the per-process in-program medians (each program: 2 warm-up + 10 timed iterations)  
- Scale: 1 (manifest default)  
- Speedup = t(baseline) / t(variant); > 1 means the variant is faster than the baseline.

## Summary

| variant | translated | compiles | PASS | geomean vs handwritten (n) | geomean vs cuda (n) | mean translate s | diagnostics | LOC | helper refs | helper #includes |
|---|---|---|---|---|---|---|---|---|---|---|
| `cuda` | 12/12 | 12/12 | 12/12 | 1.12x (12) | 1.00x | – | – | 1576 | 0 | 0 |
| `cu2sycl` | 12/12 | 12/12 | 12/12 | 1.06x (12) | 0.95x (12) | 0.49 | 1 | 1739 | 186 | 12 |
| `cu2sycl-fast` | 12/12 | 12/12 | 12/12 | 1.06x (12) | 0.95x (12) | 0.49 | 1 | 1739 | 183 | 12 |
| `syclomatic` | 12/12 | 12/12 | 12/12 | 1.05x (12) | 0.94x (12) | 2.55 | 101 | 2054 | 184 | 12 |
| `handwritten` | 12/12 | 12/12 | 12/12 | 1.00x | 0.89x (12) | – | – | 1318 | 0 | 0 |

## TIME_MS matrix (median ms; ✗ = no PASS)

| kernel | `cuda` | `cu2sycl` | `cu2sycl-fast` | `syclomatic` | `handwritten` |
|---|---|---|---|---|---|
| vector_add | 1.709 (1.00x hw) | 1.749 (0.98x hw, 0.98x cuda) | 1.751 (0.98x hw, 0.98x cuda) | 1.762 (0.97x hw, 0.97x cuda) | 1.717 (1.00x cuda) |
| saxpy_streams | 12.904 (1.00x hw) | 12.934 (1.00x hw, 1.00x cuda) | 12.918 (1.00x hw, 1.00x cuda) | 12.951 (1.00x hw, 1.00x cuda) | 12.946 (1.00x cuda) |
| reduction | 1.042 (1.01x hw) | 1.075 (0.98x hw, 0.97x cuda) | 1.097 (0.96x hw, 0.95x cuda) | 1.095 (0.96x hw, 0.95x cuda) | 1.050 (0.99x cuda) |
| matmul_tiled | 8.537 (1.38x hw) | 11.695 (1.00x hw, 0.73x cuda) | 11.702 (1.00x hw, 0.73x cuda) | 11.771 (1.00x hw, 0.73x cuda) | 11.740 (0.73x cuda) |
| transpose | 2.360 (1.02x hw) | 2.397 (1.00x hw, 0.98x cuda) | 2.402 (1.00x hw, 0.98x cuda) | 2.408 (1.00x hw, 0.98x cuda) | 2.407 (0.98x cuda) |
| histogram | 1.094 (1.01x hw) | 1.147 (0.96x hw, 0.95x cuda) | 1.159 (0.95x hw, 0.94x cuda) | 1.165 (0.95x hw, 0.94x cuda) | 1.102 (0.99x cuda) |
| stencil2d | 10.958 (1.00x hw) | 11.048 (0.99x hw, 0.99x cuda) | 11.027 (0.99x hw, 0.99x cuda) | 11.065 (0.99x hw, 0.99x cuda) | 10.949 (1.00x cuda) |
| softmax_rows | 0.575 (1.03x hw) | 0.612 (0.96x hw, 0.94x cuda) | 0.612 (0.96x hw, 0.94x cuda) | 0.651 (0.91x hw, 0.88x cuda) | 0.590 (0.97x cuda) |
| nbody | 0.765 (1.43x hw) | 0.821 (1.33x hw, 0.93x cuda) | 0.821 (1.33x hw, 0.93x cuda) | 0.834 (1.31x hw, 0.92x cuda) | 1.095 (0.70x cuda) |
| scan | 4.576 (1.00x hw) | 4.612 (1.00x hw, 0.99x cuda) | 4.610 (1.00x hw, 0.99x cuda) | 4.641 (0.99x hw, 0.99x cuda) | 4.589 (1.00x cuda) |
| spmv_csr | 1.121 (1.01x hw) | 1.140 (1.00x hw, 0.98x cuda) | 1.101 (1.03x hw, 1.02x cuda) | 1.112 (1.02x hw, 1.01x cuda) | 1.136 (0.99x cuda) |
| atomics_misc | 1.781 (1.83x hw) | 1.838 (1.77x hw, 0.97x cuda) | 1.833 (1.77x hw, 0.97x cuda) | 1.856 (1.75x hw, 0.96x cuda) | 3.251 (0.55x cuda) |

## Per-kernel details

| kernel | variant | translate s | diags | compiles | PASS | TIME_MS | vs hw | vs cuda | LOC | helper refs | helper inc | first error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_add | `cuda` | – | – | yes | yes | 1.709 | 1.00x | 1.00x | 101 | 0 | 0 |  |
| vector_add | `cu2sycl` | 0.66 | 0 | yes | yes | 1.749 | 0.98x | 0.98x | 111 | 14 | 1 |  |
| vector_add | `cu2sycl-fast` | 0.64 | 0 | yes | yes | 1.751 | 0.98x | 0.98x | 111 | 14 | 1 |  |
| vector_add | `syclomatic` | 2.46 | 5 | yes | yes | 1.762 | 0.97x | 0.97x | 128 | 13 | 1 |  |
| vector_add | `handwritten` | – | – | yes | yes | 1.717 | 1.00x | 1.00x | 76 | 0 | 0 |  |
| saxpy_streams | `cuda` | – | – | yes | yes | 12.904 | 1.00x | 1.00x | 116 | 0 | 0 |  |
| saxpy_streams | `cu2sycl` | 0.64 | 0 | yes | yes | 12.934 | 1.00x | 1.00x | 121 | 18 | 1 |  |
| saxpy_streams | `cu2sycl-fast` | 0.65 | 0 | yes | yes | 12.918 | 1.00x | 1.00x | 121 | 18 | 1 |  |
| saxpy_streams | `syclomatic` | 2.56 | 7 | yes | yes | 12.951 | 1.00x | 1.00x | 141 | 13 | 1 |  |
| saxpy_streams | `handwritten` | – | – | yes | yes | 12.946 | 1.00x | 1.00x | 100 | 0 | 0 |  |
| reduction | `cuda` | – | – | yes | yes | 1.042 | 1.01x | 1.00x | 110 | 0 | 0 |  |
| reduction | `cu2sycl` | 0.66 | 0 | yes | yes | 1.075 | 0.98x | 0.97x | 125 | 13 | 1 |  |
| reduction | `cu2sycl-fast` | 0.66 | 0 | yes | yes | 1.097 | 0.96x | 0.95x | 125 | 12 | 1 |  |
| reduction | `syclomatic` | 2.59 | 6 | yes | yes | 1.095 | 0.96x | 0.95x | 144 | 14 | 1 |  |
| reduction | `handwritten` | – | – | yes | yes | 1.050 | 1.00x | 0.99x | 80 | 0 | 0 |  |
| matmul_tiled | `cuda` | – | – | yes | yes | 8.537 | 1.38x | 1.00x | 108 | 0 | 0 |  |
| matmul_tiled | `cu2sycl` | 0.64 | 0 | yes | yes | 11.695 | 1.00x | 0.73x | 124 | 12 | 1 |  |
| matmul_tiled | `cu2sycl-fast` | 0.77 | 0 | yes | yes | 11.702 | 1.00x | 0.73x | 124 | 12 | 1 |  |
| matmul_tiled | `syclomatic` | 2.57 | 17 | yes | yes | 11.771 | 1.00x | 0.73x | 139 | 13 | 1 |  |
| matmul_tiled | `handwritten` | – | – | yes | yes | 11.740 | 1.00x | 0.73x | 96 | 0 | 0 |  |
| transpose | `cuda` | – | – | yes | yes | 2.360 | 1.02x | 1.00x | 94 | 0 | 0 |  |
| transpose | `cu2sycl` | 0.75 | 0 | yes | yes | 2.397 | 1.00x | 0.98x | 109 | 12 | 1 |  |
| transpose | `cu2sycl-fast` | 0.74 | 0 | yes | yes | 2.402 | 1.00x | 0.98x | 109 | 12 | 1 |  |
| transpose | `syclomatic` | 2.44 | 11 | yes | yes | 2.408 | 1.00x | 0.98x | 124 | 12 | 1 |  |
| transpose | `handwritten` | – | – | yes | yes | 2.407 | 1.00x | 0.98x | 88 | 0 | 0 |  |
| histogram | `cuda` | – | – | yes | yes | 1.094 | 1.01x | 1.00x | 113 | 0 | 0 |  |
| histogram | `cu2sycl` | 0.66 | 0 | yes | yes | 1.147 | 0.96x | 0.95x | 123 | 19 | 1 |  |
| histogram | `cu2sycl-fast` | 0.60 | 0 | yes | yes | 1.159 | 0.95x | 0.94x | 123 | 19 | 1 |  |
| histogram | `syclomatic` | 2.63 | 8 | yes | yes | 1.165 | 0.95x | 0.94x | 149 | 19 | 1 |  |
| histogram | `handwritten` | – | – | yes | yes | 1.102 | 1.00x | 0.99x | 99 | 0 | 0 |  |
| stencil2d | `cuda` | – | – | yes | yes | 10.958 | 1.00x | 1.00x | 125 | 0 | 0 |  |
| stencil2d | `cu2sycl` | 0.47 | 0 | yes | yes | 11.048 | 0.99x | 0.99x | 134 | 14 | 1 |  |
| stencil2d | `cu2sycl-fast` | 0.29 | 0 | yes | yes | 11.027 | 0.99x | 0.99x | 134 | 14 | 1 |  |
| stencil2d | `syclomatic` | 2.43 | 6 | yes | yes | 11.065 | 0.99x | 0.99x | 151 | 16 | 1 |  |
| stencil2d | `handwritten` | – | – | yes | yes | 10.949 | 1.00x | 1.00x | 109 | 0 | 0 |  |
| softmax_rows | `cuda` | – | – | yes | yes | 0.575 | 1.03x | 1.00x | 117 | 0 | 0 |  |
| softmax_rows | `cu2sycl` | 0.25 | 0 | yes | yes | 0.612 | 0.96x | 0.94x | 127 | 12 | 1 |  |
| softmax_rows | `cu2sycl-fast` | 0.25 | 0 | yes | yes | 0.612 | 0.96x | 0.94x | 127 | 12 | 1 |  |
| softmax_rows | `syclomatic` | 2.43 | 5 | yes | yes | 0.651 | 0.91x | 0.88x | 169 | 12 | 1 |  |
| softmax_rows | `handwritten` | – | – | yes | yes | 0.590 | 1.00x | 0.97x | 94 | 0 | 0 |  |
| nbody | `cuda` | – | – | yes | yes | 0.765 | 1.43x | 1.00x | 155 | 0 | 0 |  |
| nbody | `cu2sycl` | 0.26 | 0 | yes | yes | 0.821 | 1.33x | 0.93x | 171 | 15 | 1 |  |
| nbody | `cu2sycl-fast` | 0.33 | 0 | yes | yes | 0.821 | 1.33x | 0.93x | 171 | 15 | 1 |  |
| nbody | `syclomatic` | 2.65 | 10 | yes | yes | 0.834 | 1.31x | 0.92x | 208 | 12 | 1 |  |
| nbody | `handwritten` | – | – | yes | yes | 1.095 | 1.00x | 0.70x | 145 | 0 | 0 |  |
| scan | `cuda` | – | – | yes | yes | 4.576 | 1.00x | 1.00x | 173 | 0 | 0 |  |
| scan | `cu2sycl` | 0.31 | 0 | yes | yes | 4.612 | 1.00x | 0.99x | 207 | 14 | 1 |  |
| scan | `cu2sycl-fast` | 0.32 | 0 | yes | yes | 4.610 | 1.00x | 0.99x | 207 | 13 | 1 |  |
| scan | `syclomatic` | 2.63 | 11 | yes | yes | 4.641 | 0.99x | 0.99x | 233 | 14 | 1 |  |
| scan | `handwritten` | – | – | yes | yes | 4.589 | 1.00x | 1.00x | 136 | 0 | 0 |  |
| spmv_csr | `cuda` | – | – | yes | yes | 1.121 | 1.01x | 1.00x | 121 | 0 | 0 |  |
| spmv_csr | `cu2sycl` | 0.35 | 0 | yes | yes | 1.140 | 1.00x | 0.98x | 131 | 14 | 1 |  |
| spmv_csr | `cu2sycl-fast` | 0.24 | 0 | yes | yes | 1.101 | 1.03x | 1.02x | 131 | 13 | 1 |  |
| spmv_csr | `syclomatic` | 2.53 | 8 | yes | yes | 1.112 | 1.02x | 1.01x | 154 | 14 | 1 |  |
| spmv_csr | `handwritten` | – | – | yes | yes | 1.136 | 1.00x | 0.99x | 108 | 0 | 0 |  |
| atomics_misc | `cuda` | – | – | yes | yes | 1.781 | 1.83x | 1.00x | 243 | 0 | 0 |  |
| atomics_misc | `cu2sycl` | 0.25 | 1 | yes | yes | 1.838 | 1.77x | 0.97x | 256 | 29 | 1 |  |
| atomics_misc | `cu2sycl-fast` | 0.35 | 1 | yes | yes | 1.833 | 1.77x | 0.97x | 256 | 29 | 1 |  |
| atomics_misc | `syclomatic` | 2.69 | 7 | yes | yes | 1.856 | 1.75x | 0.96x | 314 | 32 | 1 |  |
| atomics_misc | `handwritten` | – | – | yes | yes | 3.251 | 1.00x | 0.55x | 187 | 0 | 0 |  |

Notes: LOC = non-blank, non-comment lines of the single generated/compiled source file (helper headers `cu2sycl/runtime.hpp` and `dpct/*.hpp` are not counted). Helper refs = `dpct::` + `cu2sycl::` tokens outside comments. Translate time = wall time of the translator process (cu2sycl: host Python subprocess; c2s: inside the build machine). Diagnostics: cu2sycl = entries in `--report` JSON; c2s = `DPCT1xxx` warnings in its output.
