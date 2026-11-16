# cu2sycl benchmark — backend `local`

- Generated: 2026-11-15T20:52:26  
- Device: WSL (Ubuntu-24.04), DPC++ 7.2 JIT spir64 on Intel OpenCL CPU runtime (opencl:cpu)  
- Repeats: 3 process runs per variant; TIME_MS = median of the per-process in-program medians (each program: 2 warm-up + 10 timed iterations)  
- Scale: manifest local_scale (default 1)  
- Speedup = t(baseline) / t(variant); > 1 means the variant is faster than the baseline.

## Summary

| variant | translated | compiles | PASS | geomean vs handwritten (n) | geomean vs cuda (n) | mean translate s | diagnostics | LOC | helper refs | helper #includes |
|---|---|---|---|---|---|---|---|---|---|---|
| `cu2sycl` | 12/12 | 12/12 | 12/12 | 0.59x (12) | – | 0.85 | 1 | 1739 | 186 | 12 |
| `cu2sycl-fast` | 12/12 | 12/12 | 12/12 | 0.54x (12) | – | 0.80 | 1 | 1739 | 183 | 12 |
| `syclomatic` | 12/12 | 12/12 | 11/12 | 0.55x (11) | – | 7.68 | 101 | 2054 | 184 | 12 |
| `handwritten` | 12/12 | 12/12 | 12/12 | 1.00x | – | – | – | 1318 | 0 | 0 |

## TIME_MS matrix (median ms; ✗ = no PASS)

| kernel | `cu2sycl` | `cu2sycl-fast` | `syclomatic` | `handwritten` |
|---|---|---|---|---|
| vector_add | 83.500 (0.23x hw) | 73.538 (0.27x hw) | 71.141 (0.28x hw) | 19.587 |
| saxpy_streams | 34.848 (1.01x hw) | 32.803 (1.07x hw) | 37.393 (0.94x hw) | 35.064 |
| reduction | 33.123 (1.10x hw) | 29.695 (1.23x hw) | 36.899 (0.99x hw) | 36.577 |
| matmul_tiled | 624.465 (1.46x hw) | 1277.765 (0.71x hw) | 1304.816 (0.70x hw) | 909.020 |
| transpose | 54.984 (1.20x hw) | 82.833 (0.80x hw) | 68.142 (0.97x hw) | 66.252 |
| histogram | 285.874 (0.77x hw) | 248.342 (0.89x hw) | 220.236 (1.00x hw) | 220.897 |
| stencil2d | 614.200 (0.46x hw) | 640.846 (0.44x hw) | 561.653 (0.50x hw) | 282.279 |
| softmax_rows | 42.013 (0.45x hw) | 40.144 (0.47x hw) | ✗ run | 19.012 |
| nbody | 90.229 (0.96x hw) | 105.906 (0.81x hw) | 71.385 (1.21x hw) | 86.296 |
| scan | 401.645 (0.18x hw) | 383.668 (0.19x hw) | 387.289 (0.18x hw) | 71.621 |
| spmv_csr | 349.949 (0.14x hw) | 414.094 (0.11x hw) | 599.256 (0.08x hw) | 47.279 |
| atomics_misc | 154.796 (1.02x hw) | 182.344 (0.87x hw) | 167.277 (0.94x hw) | 157.773 |

## Per-kernel details

| kernel | variant | translate s | diags | compiles | PASS | TIME_MS | vs hw | vs cuda | LOC | helper refs | helper inc | first error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_add | `cu2sycl` | 0.68 | 0 | yes | yes | 83.500 | 0.23x | – | 111 | 14 | 1 |  |
| vector_add | `cu2sycl-fast` | 0.48 | 0 | yes | yes | 73.538 | 0.27x | – | 111 | 14 | 1 |  |
| vector_add | `syclomatic` | 4.78 | 5 | yes | yes | 71.141 | 0.28x | – | 128 | 13 | 1 |  |
| vector_add | `handwritten` | – | – | yes | yes | 19.587 | 1.00x | – | 76 | 0 | 0 |  |
| saxpy_streams | `cu2sycl` | 0.40 | 0 | yes | yes | 34.848 | 1.01x | – | 121 | 18 | 1 |  |
| saxpy_streams | `cu2sycl-fast` | 0.33 | 0 | yes | yes | 32.803 | 1.07x | – | 121 | 18 | 1 |  |
| saxpy_streams | `syclomatic` | 6.83 | 7 | yes | yes | 37.393 | 0.94x | – | 141 | 13 | 1 |  |
| saxpy_streams | `handwritten` | – | – | yes | yes | 35.064 | 1.00x | – | 100 | 0 | 0 |  |
| reduction | `cu2sycl` | 0.41 | 0 | yes | yes | 33.123 | 1.10x | – | 125 | 13 | 1 |  |
| reduction | `cu2sycl-fast` | 0.37 | 0 | yes | yes | 29.695 | 1.23x | – | 125 | 12 | 1 |  |
| reduction | `syclomatic` | 7.20 | 6 | yes | yes | 36.899 | 0.99x | – | 144 | 14 | 1 |  |
| reduction | `handwritten` | – | – | yes | yes | 36.577 | 1.00x | – | 80 | 0 | 0 |  |
| matmul_tiled | `cu2sycl` | 0.55 | 0 | yes | yes | 624.465 | 1.46x | – | 124 | 12 | 1 |  |
| matmul_tiled | `cu2sycl-fast` | 0.76 | 0 | yes | yes | 1277.765 | 0.71x | – | 124 | 12 | 1 |  |
| matmul_tiled | `syclomatic` | 11.45 | 17 | yes | yes | 1304.816 | 0.70x | – | 139 | 13 | 1 |  |
| matmul_tiled | `handwritten` | – | – | yes | yes | 909.020 | 1.00x | – | 96 | 0 | 0 |  |
| transpose | `cu2sycl` | 0.37 | 0 | yes | yes | 54.984 | 1.20x | – | 109 | 12 | 1 |  |
| transpose | `cu2sycl-fast` | 0.38 | 0 | yes | yes | 82.833 | 0.80x | – | 109 | 12 | 1 |  |
| transpose | `syclomatic` | 5.37 | 11 | yes | yes | 68.142 | 0.97x | – | 124 | 12 | 1 |  |
| transpose | `handwritten` | – | – | yes | yes | 66.252 | 1.00x | – | 88 | 0 | 0 |  |
| histogram | `cu2sycl` | 0.61 | 0 | yes | yes | 285.874 | 0.77x | – | 123 | 19 | 1 |  |
| histogram | `cu2sycl-fast` | 1.09 | 0 | yes | yes | 248.342 | 0.89x | – | 123 | 19 | 1 |  |
| histogram | `syclomatic` | 11.65 | 8 | yes | yes | 220.236 | 1.00x | – | 149 | 19 | 1 |  |
| histogram | `handwritten` | – | – | yes | yes | 220.897 | 1.00x | – | 99 | 0 | 0 |  |
| stencil2d | `cu2sycl` | 1.01 | 0 | yes | yes | 614.200 | 0.46x | – | 134 | 14 | 1 |  |
| stencil2d | `cu2sycl-fast` | 1.01 | 0 | yes | yes | 640.846 | 0.44x | – | 134 | 14 | 1 |  |
| stencil2d | `syclomatic` | 5.24 | 6 | yes | yes | 561.653 | 0.50x | – | 151 | 16 | 1 |  |
| stencil2d | `handwritten` | – | – | yes | yes | 282.279 | 1.00x | – | 109 | 0 | 0 |  |
| softmax_rows | `cu2sycl` | 1.05 | 0 | yes | yes | 42.013 | 0.45x | – | 127 | 12 | 1 |  |
| softmax_rows | `cu2sycl-fast` | 0.85 | 0 | yes | yes | 40.144 | 0.47x | – | 127 | 12 | 1 |  |
| softmax_rows | `syclomatic` | 5.52 | 5 | yes | **no** | – | – | – | 169 | 12 | 1 | RESULT FAIL 32_mismatches_maxerr_2.50597e-06 |
| softmax_rows | `handwritten` | – | – | yes | yes | 19.012 | 1.00x | – | 94 | 0 | 0 |  |
| nbody | `cu2sycl` | 1.38 | 0 | yes | yes | 90.229 | 0.96x | – | 171 | 15 | 1 |  |
| nbody | `cu2sycl-fast` | 1.13 | 0 | yes | yes | 105.906 | 0.81x | – | 171 | 15 | 1 |  |
| nbody | `syclomatic` | 10.53 | 10 | yes | yes | 71.385 | 1.21x | – | 208 | 12 | 1 |  |
| nbody | `handwritten` | – | – | yes | yes | 86.296 | 1.00x | – | 145 | 0 | 0 |  |
| scan | `cu2sycl` | 1.15 | 0 | yes | yes | 401.645 | 0.18x | – | 207 | 14 | 1 |  |
| scan | `cu2sycl-fast` | 1.43 | 0 | yes | yes | 383.668 | 0.19x | – | 207 | 13 | 1 |  |
| scan | `syclomatic` | 6.42 | 11 | yes | yes | 387.289 | 0.18x | – | 233 | 14 | 1 |  |
| scan | `handwritten` | – | – | yes | yes | 71.621 | 1.00x | – | 136 | 0 | 0 |  |
| spmv_csr | `cu2sycl` | 1.90 | 0 | yes | yes | 349.949 | 0.14x | – | 131 | 14 | 1 |  |
| spmv_csr | `cu2sycl-fast` | 0.78 | 0 | yes | yes | 414.094 | 0.11x | – | 131 | 13 | 1 |  |
| spmv_csr | `syclomatic` | 5.43 | 8 | yes | yes | 599.256 | 0.08x | – | 154 | 14 | 1 |  |
| spmv_csr | `handwritten` | – | – | yes | yes | 47.279 | 1.00x | – | 108 | 0 | 0 |  |
| atomics_misc | `cu2sycl` | 0.67 | 1 | yes | yes | 154.796 | 1.02x | – | 256 | 29 | 1 |  |
| atomics_misc | `cu2sycl-fast` | 1.03 | 1 | yes | yes | 182.344 | 0.87x | – | 256 | 29 | 1 |  |
| atomics_misc | `syclomatic` | 11.70 | 7 | yes | yes | 167.277 | 0.94x | – | 314 | 32 | 1 |  |
| atomics_misc | `handwritten` | – | – | yes | yes | 157.773 | 1.00x | – | 187 | 0 | 0 |  |

Notes: LOC = non-blank, non-comment lines of the single generated/compiled source file (helper headers `cu2sycl/runtime.hpp` and `dpct/*.hpp` are not counted). Helper refs = `dpct::` + `cu2sycl::` tokens outside comments. Translate time = wall time of the translator process (cu2sycl: host Python subprocess; c2s: inside the build machine). Diagnostics: cu2sycl = entries in `--report` JSON; c2s = `DPCT1xxx` warnings in its output.
