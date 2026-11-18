#!/usr/bin/env bash
# Dump PTX and SASS of both builds of a staged kernel (run inside the Modal
# image from the staging root, e.g. via llmk_modal.py::sh --only NAME):
#   bash extra/dump_isa.sh NAME [extra nvcc flags...]
# Writes isa/NAME/{cuda,cu2sycl}.{ptx,sass} and prints a per-kernel summary
# (registers, spills, shared memory, instruction counts by class).
set -u
N=$1; shift
OUT=isa/$N; mkdir -p "$OUT"
(cd "$N-cuda" && nvcc -O3 -std=c++17 -w -arch=sm_$CU2SYCL_SM -lineinfo -I. "$@" -ptx main.cu -o "../$OUT/cuda.ptx" &&
 nvcc -O3 -std=c++17 -w -arch=sm_$CU2SYCL_SM -I. "$@" -cubin main.cu -o "../$OUT/cuda.cubin" -Xptxas -v 2> "../$OUT/cuda.ptxas.txt")
cuobjdump -sass "$OUT/cuda.cubin" > "$OUT/cuda.sass" 2>/dev/null
(cd "$N-cu2sycl" && mkdir -p tmp && $CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w -Iinclude -I. ${SYCL_EXTRA:-} \
   -save-temps=obj -o tmp/main main.cpp >/dev/null 2>&1)
# the device PTX: every nvptx .s with kernel entries (DPC++ may emit several modules)
: > "$OUT/cu2sycl.ptx"; : > "$OUT/cu2sycl.sass"; : > "$OUT/cu2sycl.ptxas.txt"
i=0
for s in $(grep -l '\.entry ' "$N-cu2sycl"/tmp/*nvptx*.s 2>/dev/null); do
  cat "$s" >> "$OUT/cu2sycl.ptx"; cp "$s" "$OUT/cu2sycl.$i.ptx"
  ptxas -arch=sm_$CU2SYCL_SM -v "$s" -o "$OUT/cu2sycl.$i.cubin" 2>> "$OUT/cu2sycl.ptxas.txt"
  cuobjdump -sass "$OUT/cu2sycl.$i.cubin" >> "$OUT/cu2sycl.sass" 2>/dev/null
  i=$((i + 1))
done
echo "== ptxas (cuda)"; grep -E "Compiling|Used|spill" "$OUT/cuda.ptxas.txt" | sed 's/^ptxas info *: //' | paste - - - | cut -c1-300
echo "== ptxas (cu2sycl)"; grep -E "Compiling|Used|spill" "$OUT/cu2sycl.ptxas.txt" | sed 's/^ptxas info *: //' | paste - - - | cut -c1-300
python3 - "$OUT" <<'EOF'
import re, sys, collections
out = sys.argv[1]
for v in ("cuda", "cu2sycl"):
    txt = open(f"{out}/{v}.sass", errors="replace").read()
    funcs = re.split(r"\n\s*Function : ", txt)[1:]
    print(f"== SASS {v}")
    for f in funcs:
        name = f.splitlines()[0].strip()
        ops = re.findall(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", f)
        c = collections.Counter(o.split(".")[0] for o in ops)
        top = " ".join(f"{k}:{n}" for k, n in c.most_common(14))
        print(f"{len(ops):5d} {name[:90]}\n      {top}")
EOF
