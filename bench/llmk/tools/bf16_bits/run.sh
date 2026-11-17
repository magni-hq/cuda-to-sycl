# Exact-bits check of scalar/paired __nv_bfloat16 arithmetic: cu2sycl vs nvcc.
#   PYTHONPATH=src python -m cu2sycl bench/llmk/tools/bf16_bits/bf16ops.cu -o bench/llmk/tools/bf16_bits/out -q --cuda-arch 890
#   python -m modal run bench/llmk/llmk_modal.py::sh --gpu --extra bench/llmk/tools/bf16_bits --cmd 'bash extra/run.sh'
# Prints one line per op (hash of 4.2M results for both builds, SAME/DIFF) and
# the first differing operands of any op that differs.
set -u
cd extra
nvcc -O3 -std=c++17 -w -arch=sm_$CU2SYCL_SM bf16ops.cu -o cuda_ops 2>&1 | tail -5
(cd out && $CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w -Iinclude -I. bf16ops.cpp -o ../sycl_ops 2>&1 | grep -E "error" -A3 | head -40)
./cuda_ops cuda.bin > cuda.txt; ./sycl_ops sycl.bin > sycl.txt
paste cuda.txt sycl.txt | awk '{print $1,$2,$4,$8, ($4==$8?"SAME":"DIFF")}'
python3 - <<'PY'
import array
a=array.array('H'); a.frombytes(open('cuda.bin','rb').read())
b=array.array('H'); b.frombytes(open('sycl.bin','rb').read())
N=24
for op in range(N):
    d=[i for i in range(op,len(a),N) if a[i]!=b[i]]
    if d:
        i=d[0]//N
        print(f"op {op}: {len(d)} diffs; first a=0x{i&0xffff:04x} bidx={i>>16} cuda=0x{a[d[0]]:04x} sycl=0x{b[d[0]]:04x}")
PY
