# cu2sycl benchmark — backend `modal`

- Generated: 2026-11-15T20:52:59  
- Device: NVIDIA L4, 8.9, 610.57.04, 23034 MiB, 2040 MHz  
- Repeats: 3 process runs per variant; TIME_MS = median of the per-process in-program medians (each program: 2 warm-up + 10 timed iterations)  
- Scale: 1 (manifest default)  
- Speedup = t(baseline) / t(variant); > 1 means the variant is faster than the baseline.

## Summary

| variant | translated | compiles | PASS | geomean vs handwritten (n) | geomean vs cuda (n) | mean translate s | diagnostics | LOC | helper refs | helper #includes |
|---|---|---|---|---|---|---|---|---|---|---|
| `cuda` | 12/12 | 12/12 | 12/12 | 1.11x (12) | 1.00x | – | – | 1576 | 0 | 0 |
| `cu2sycl` | 12/12 | 12/12 | 12/12 | 1.06x (12) | 0.95x (12) | 0.85 | 1 | 1739 | 186 | 12 |
| `cu2sycl-fast` | 12/12 | 12/12 | 12/12 | 1.06x (12) | 0.96x (12) | 0.98 | 1 | 1739 | 183 | 12 |
| `syclomatic` | 12/12 | 12/12 | 12/12 | 1.04x (12) | 0.93x (12) | 2.59 | 101 | 2054 | 184 | 12 |
| `handwritten` | 12/12 | 12/12 | 12/12 | 1.00x | 0.90x (12) | – | – | 1318 | 0 | 0 |

## TIME_MS matrix (median ms; ✗ = no PASS)

| kernel | `cuda` | `cu2sycl` | `cu2sycl-fast` | `syclomatic` | `handwritten` |
|---|---|---|---|---|---|
| vector_add | 1.688 (0.97x hw) | 1.727 (0.95x hw, 0.98x cuda) | 1.716 (0.95x hw, 0.98x cuda) | 1.739 (0.94x hw, 0.97x cuda) | 1.635 (1.03x cuda) |
| saxpy_streams | 12.707 (1.00x hw) | 12.710 (0.99x hw, 1.00x cuda) | 12.776 (0.99x hw, 0.99x cuda) | 12.898 (0.98x hw, 0.99x cuda) | 12.644 (1.00x cuda) |
| reduction | 1.045 (1.01x hw) | 1.077 (0.98x hw, 0.97x cuda) | 1.075 (0.98x hw, 0.97x cuda) | 1.102 (0.95x hw, 0.95x cuda) | 1.051 (0.99x cuda) |
| matmul_tiled | 7.757 (1.41x hw) | 10.787 (1.01x hw, 0.72x cuda) | 10.774 (1.02x hw, 0.72x cuda) | 10.836 (1.01x hw, 0.72x cuda) | 10.943 (0.71x cuda) |
| transpose | 2.369 (1.00x hw) | 2.396 (0.99x hw, 0.99x cuda) | 2.406 (0.99x hw, 0.98x cuda) | 2.453 (0.97x hw, 0.97x cuda) | 2.379 (1.00x cuda) |
| histogram | 1.092 (1.01x hw) | 1.151 (0.96x hw, 0.95x cuda) | 1.143 (0.96x hw, 0.96x cuda) | 1.168 (0.94x hw, 0.93x cuda) | 1.099 (0.99x cuda) |
| stencil2d | 11.376 (0.96x hw) | 10.975 (1.00x hw, 1.04x cuda) | 11.009 (0.99x hw, 1.03x cuda) | 11.035 (0.99x hw, 1.03x cuda) | 10.938 (1.04x cuda) |
| softmax_rows | 0.574 (1.00x hw) | 0.606 (0.95x hw, 0.95x cuda) | 0.604 (0.95x hw, 0.95x cuda) | 0.672 (0.86x hw, 0.85x cuda) | 0.577 (1.00x cuda) |
| nbody | 0.739 (1.46x hw) | 0.791 (1.36x hw, 0.93x cuda) | 0.790 (1.36x hw, 0.94x cuda) | 0.821 (1.31x hw, 0.90x cuda) | 1.077 (0.69x cuda) |
| scan | 4.579 (1.00x hw) | 4.614 (1.00x hw, 0.99x cuda) | 4.620 (0.99x hw, 0.99x cuda) | 4.648 (0.99x hw, 0.99x cuda) | 4.595 (1.00x cuda) |
| spmv_csr | 1.123 (1.01x hw) | 1.134 (1.00x hw, 0.99x cuda) | 1.097 (1.04x hw, 1.02x cuda) | 1.115 (1.02x hw, 1.01x cuda) | 1.136 (0.99x cuda) |
| atomics_misc | 1.796 (1.79x hw) | 1.839 (1.75x hw, 0.98x cuda) | 1.841 (1.75x hw, 0.98x cuda) | 1.874 (1.72x hw, 0.96x cuda) | 3.221 (0.56x cuda) |

## Per-kernel details

| kernel | variant | translate s | diags | compiles | PASS | TIME_MS | vs hw | vs cuda | LOC | helper refs | helper inc | first error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_add | `cuda` | – | – | yes | yes | 1.688 | 0.97x | 1.00x | 101 | 0 | 0 |  |
| vector_add | `cu2sycl` | 0.61 | 0 | yes | yes | 1.727 | 0.95x | 0.98x | 111 | 14 | 1 |  |
| vector_add | `cu2sycl-fast` | 0.84 | 0 | yes | yes | 1.716 | 0.95x | 0.98x | 111 | 14 | 1 |  |
| vector_add | `syclomatic` | 2.43 | 5 | yes | yes | 1.739 | 0.94x | 0.97x | 128 | 13 | 1 |  |
| vector_add | `handwritten` | – | – | yes | yes | 1.635 | 1.00x | 1.03x | 76 | 0 | 0 |  |
| saxpy_streams | `cuda` | – | – | yes | yes | 12.707 | 1.00x | 1.00x | 116 | 0 | 0 |  |
| saxpy_streams | `cu2sycl` | 0.97 | 0 | yes | yes | 12.710 | 0.99x | 1.00x | 121 | 18 | 1 |  |
| saxpy_streams | `cu2sycl-fast` | 1.31 | 0 | yes | yes | 12.776 | 0.99x | 0.99x | 121 | 18 | 1 |  |
| saxpy_streams | `syclomatic` | 2.69 | 7 | yes | yes | 12.898 | 0.98x | 0.99x | 141 | 13 | 1 |  |
| saxpy_streams | `handwritten` | – | – | yes | yes | 12.644 | 1.00x | 1.00x | 100 | 0 | 0 |  |
| reduction | `cuda` | – | – | yes | yes | 1.045 | 1.01x | 1.00x | 110 | 0 | 0 |  |
| reduction | `cu2sycl` | 0.63 | 0 | yes | yes | 1.077 | 0.98x | 0.97x | 125 | 13 | 1 |  |
| reduction | `cu2sycl-fast` | 0.55 | 0 | yes | yes | 1.075 | 0.98x | 0.97x | 125 | 12 | 1 |  |
| reduction | `syclomatic` | 2.73 | 6 | yes | yes | 1.102 | 0.95x | 0.95x | 144 | 14 | 1 |  |
| reduction | `handwritten` | – | – | yes | yes | 1.051 | 1.00x | 0.99x | 80 | 0 | 0 |  |
| matmul_tiled | `cuda` | – | – | yes | yes | 7.757 | 1.41x | 1.00x | 108 | 0 | 0 |  |
| matmul_tiled | `cu2sycl` | 0.65 | 0 | yes | yes | 10.787 | 1.01x | 0.72x | 124 | 12 | 1 |  |
| matmul_tiled | `cu2sycl-fast` | 0.74 | 0 | yes | yes | 10.774 | 1.02x | 0.72x | 124 | 12 | 1 |  |
| matmul_tiled | `syclomatic` | 2.70 | 17 | yes | yes | 10.836 | 1.01x | 0.72x | 139 | 13 | 1 |  |
| matmul_tiled | `handwritten` | – | – | yes | yes | 10.943 | 1.00x | 0.71x | 96 | 0 | 0 |  |
| transpose | `cuda` | – | – | yes | yes | 2.369 | 1.00x | 1.00x | 94 | 0 | 0 |  |
| transpose | `cu2sycl` | 0.63 | 0 | yes | yes | 2.396 | 0.99x | 0.99x | 109 | 12 | 1 |  |
| transpose | `cu2sycl-fast` | 0.72 | 0 | yes | yes | 2.406 | 0.99x | 0.98x | 109 | 12 | 1 |  |
| transpose | `syclomatic` | 2.43 | 11 | yes | yes | 2.453 | 0.97x | 0.97x | 124 | 12 | 1 |  |
| transpose | `handwritten` | – | – | yes | yes | 2.379 | 1.00x | 1.00x | 88 | 0 | 0 |  |
| histogram | `cuda` | – | – | yes | yes | 1.092 | 1.01x | 1.00x | 113 | 0 | 0 |  |
| histogram | `cu2sycl` | 0.68 | 0 | yes | yes | 1.151 | 0.96x | 0.95x | 123 | 19 | 1 |  |
| histogram | `cu2sycl-fast` | 0.94 | 0 | yes | yes | 1.143 | 0.96x | 0.96x | 123 | 19 | 1 |  |
| histogram | `syclomatic` | 2.73 | 8 | yes | yes | 1.168 | 0.94x | 0.93x | 149 | 19 | 1 |  |
| histogram | `handwritten` | – | – | yes | yes | 1.099 | 1.00x | 0.99x | 99 | 0 | 0 |  |
| stencil2d | `cuda` | – | – | yes | yes | 11.376 | 0.96x | 1.00x | 125 | 0 | 0 |  |
| stencil2d | `cu2sycl` | 0.93 | 0 | yes | yes | 10.975 | 1.00x | 1.04x | 134 | 14 | 1 |  |
| stencil2d | `cu2sycl-fast` | 0.85 | 0 | yes | yes | 11.009 | 0.99x | 1.03x | 134 | 14 | 1 |  |
| stencil2d | `syclomatic` | 2.43 | 6 | yes | yes | 11.035 | 0.99x | 1.03x | 151 | 16 | 1 |  |
| stencil2d | `handwritten` | – | – | yes | yes | 10.938 | 1.00x | 1.04x | 109 | 0 | 0 |  |
| softmax_rows | `cuda` | – | – | yes | yes | 0.574 | 1.00x | 1.00x | 117 | 0 | 0 |  |
| softmax_rows | `cu2sycl` | 0.85 | 0 | yes | yes | 0.606 | 0.95x | 0.95x | 127 | 12 | 1 |  |
| softmax_rows | `cu2sycl-fast` | 0.97 | 0 | yes | yes | 0.604 | 0.95x | 0.95x | 127 | 12 | 1 |  |
| softmax_rows | `syclomatic` | 2.43 | 5 | yes | yes | 0.672 | 0.86x | 0.85x | 169 | 12 | 1 |  |
| softmax_rows | `handwritten` | – | – | yes | yes | 0.577 | 1.00x | 1.00x | 94 | 0 | 0 |  |
| nbody | `cuda` | – | – | yes | yes | 0.739 | 1.46x | 1.00x | 155 | 0 | 0 |  |
| nbody | `cu2sycl` | 1.47 | 0 | yes | yes | 0.791 | 1.36x | 0.93x | 171 | 15 | 1 |  |
| nbody | `cu2sycl-fast` | 1.08 | 0 | yes | yes | 0.790 | 1.36x | 0.94x | 171 | 15 | 1 |  |
| nbody | `syclomatic` | 2.74 | 10 | yes | yes | 0.821 | 1.31x | 0.90x | 208 | 12 | 1 |  |
| nbody | `handwritten` | – | – | yes | yes | 1.077 | 1.00x | 0.69x | 145 | 0 | 0 |  |
| scan | `cuda` | – | – | yes | yes | 4.579 | 1.00x | 1.00x | 173 | 0 | 0 |  |
| scan | `cu2sycl` | 0.73 | 0 | yes | yes | 4.614 | 1.00x | 0.99x | 207 | 14 | 1 |  |
| scan | `cu2sycl-fast` | 0.90 | 0 | yes | yes | 4.620 | 0.99x | 0.99x | 207 | 13 | 1 |  |
| scan | `syclomatic` | 2.54 | 11 | yes | yes | 4.648 | 0.99x | 0.99x | 233 | 14 | 1 |  |
| scan | `handwritten` | – | – | yes | yes | 4.595 | 1.00x | 1.00x | 136 | 0 | 0 |  |
| spmv_csr | `cuda` | – | – | yes | yes | 1.123 | 1.01x | 1.00x | 121 | 0 | 0 |  |
| spmv_csr | `cu2sycl` | 1.09 | 0 | yes | yes | 1.134 | 1.00x | 0.99x | 131 | 14 | 1 |  |
| spmv_csr | `cu2sycl-fast` | 1.84 | 0 | yes | yes | 1.097 | 1.04x | 1.02x | 131 | 13 | 1 |  |
| spmv_csr | `syclomatic` | 2.50 | 8 | yes | yes | 1.115 | 1.02x | 1.01x | 154 | 14 | 1 |  |
| spmv_csr | `handwritten` | – | – | yes | yes | 1.136 | 1.00x | 0.99x | 108 | 0 | 0 |  |
| atomics_misc | `cuda` | – | – | yes | yes | 1.796 | 1.79x | 1.00x | 243 | 0 | 0 |  |
| atomics_misc | `cu2sycl` | 1.00 | 1 | yes | yes | 1.839 | 1.75x | 0.98x | 256 | 29 | 1 |  |
| atomics_misc | `cu2sycl-fast` | 1.03 | 1 | yes | yes | 1.841 | 1.75x | 0.98x | 256 | 29 | 1 |  |
| atomics_misc | `syclomatic` | 2.74 | 7 | yes | yes | 1.874 | 1.72x | 0.96x | 314 | 32 | 1 |  |
| atomics_misc | `handwritten` | – | – | yes | yes | 3.221 | 1.00x | 0.56x | 187 | 0 | 0 |  |

Notes: LOC = non-blank, non-comment lines of the single generated/compiled source file (helper headers `cu2sycl/runtime.hpp` and `dpct/*.hpp` are not counted). Helper refs = `dpct::` + `cu2sycl::` tokens outside comments. Translate time = wall time of the translator process (cu2sycl: host Python subprocess; c2s: inside the build machine). Diagnostics: cu2sycl = entries in `--report` JSON; c2s = `DPCT1xxx` warnings in its output.
