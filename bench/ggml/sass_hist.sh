#!/bin/sh
# SASS opcode histogram of one kernel in the translated backend (cwd) and in
# the nvcc build (/vol/backends/cuda).  $1: grep pattern for the SYCL kernel's
# mangled name, $2: pattern for the CUDA kernel.  Device images of the SYCL
# backend are dumped with SYCL_DUMP_IMAGES while llama-bench loads them.
SP=${1:-"mul_mat_vec_q_switch_fusionIL9ggml_type2ELi1ELb1ELb0E"}
CP=${2:-"mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb1ELb0E"}
SYCL_DUMP_IMAGES=1 timeout 300 ../bin/llama-bench -m "$MODEL" -ngl 99 -p 0 -n 2 -r 1 >/dev/null 2>&1
f=$(grep -l "$SP" sycl_nvptx64*.bin | head -1)
hist() {  # stdin: one kernel's SASS
  grep -oE "^\s+/\*[0-9a-f]+\*/\s+(@!?U?P[0-9T] )?[A-Z][A-Z0-9_.]*" | awk '{print $NF}' | sed -E 's/\..*//' |
    sort | uniq -c | sort -rn | head -28
}
one() {  # $1 file, $2 pattern: SASS of the first function matching
  cuobjdump -sass "$1" 2>/dev/null | awk -v p="$2" '/Function : /{on = ($0 ~ p); n += on} on && n == 1'
}
echo "=== sycl $f"
one "$f" "$SP" > s.sass; grep -m1 "Function" s.sass | cut -c1-160; wc -l < s.sass; hist < s.sass
echo "=== cuda"
one /vol/backends/cuda/libggml-cuda.so "$CP" > c.sass; grep -m1 "Function" c.sass | cut -c1-160; wc -l < c.sass; hist < c.sass
echo "=== sycl main loop sample"
awk '/DP4A|IDP/{print NR}' s.sass | head -1 | xargs -I{} sh -c 'sed -n "$(({}-40)),$(({}+40))p" s.sass' | cut -c1-110
echo "=== cuda main loop sample"
awk '/DP4A|IDP/{print NR}' c.sass | head -1 | xargs -I{} sh -c 'sed -n "$(({}-40)),$(({}+40))p" c.sass' | cut -c1-110
