# HeCBench across GPUs

Same suite, translator and harness on each GPU type; every program's three variants run in one container. Speed is relative to CUDA on that GPU, over programs where all three pass.

| GPU | CUDA passes | native SYCL passes | cu2sycl passes | all pass | native geomean | native median | cu2sycl geomean | cu2sycl median | cu2sycl capped at 1.1× | cu2sycl within ±10% |
|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA L4, 610.57.04 | 167/183 | 157/183 | 167/183 | 156 | 0.892× | 0.997× | 0.995× | 0.998× | 0.967× | 123/156 |
| NVIDIA A10, 610.57.04 | 169/183 | 158/183 | 168/183 | 157 | 0.866× | 0.998× | 1.004× | 0.998× | 0.969× | 125/157 |
| NVIDIA A100-SXM4-40GB, 610.57.04 | 168/183 | 159/183 | 169/183 | 158 | 0.857× | 0.995× | 0.998× | 0.996× | 0.958× | 110/158 |
