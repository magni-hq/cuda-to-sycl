#!/bin/sh
# Nsight Compute metrics for decode kernels: translated backend (cwd) vs the
# nvcc build (/vol/backends/cuda), same container.  Run via
#   ggml_modal.py::diag_cmd --cmd "$(cat ncu_cmp.sh)"   (or base64-staged)
# $1: kernel-name regex (default: decode kernels)
NCU=$(ls /opt/nvidia/nsight-compute/*/ncu | head -1)
RE=${1:-"mul_mat_vec_q|flash_attn_ext_vec|quantize_q8_1|rms_norm_f32"}
M="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,launch__registers_per_thread,launch__block_size,launch__grid_size,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_global_ld.sum"
here=$(pwd)
for v in sycl cuda; do
  if [ $v = cuda ]; then mkdir -p ../bec && cp /vol/backends/cuda/libggml-cuda.so ../bec/ && cd ../bec; fi
  echo "=== $v"
  $NCU --clock-control none --metrics $M --kernel-name "regex:$RE" --launch-skip ${SKIP:-120} --launch-count ${COUNT:-16} --csv \
      ../bin/llama-bench -m "$MODEL" -ngl 99 -p 0 -n 8 -r 1 2>/dev/null > ncu_$v.csv
  python3 - ncu_$v.csv <<'EOF'
import csv, sys, collections
h = None
d = collections.OrderedDict()
for r in csv.reader(open(sys.argv[1])):
    if r and r[0] == "ID":
        h = r
        continue
    if h and len(r) == len(h):
        x = dict(zip(h, r))
        k = (int(x["ID"]), x["Kernel Name"])
        d.setdefault(k, {})[x["Metric Name"]] = x["Metric Value"]
short = {"gpu__time_duration.sum": "ns", "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram%",
         "dram__bytes_read.sum": "rdB", "sm__warps_active.avg.pct_of_peak_sustained_active": "occ%",
         "smsp__inst_executed.sum": "inst", "launch__registers_per_thread": "reg", "launch__block_size": "blk",
         "launch__grid_size": "grid", "smsp__sass_inst_executed_op_local_ld.sum": "ldloc",
         "smsp__sass_inst_executed_op_global_ld.sum": "ldg"}
import re
for (i, n), m in d.items():
    nm = re.sub(r"^_ZTSZL?\d*|^_Z\d+", "", n)[:48]
    print(i, nm, " ".join(f"{short.get(a, a)}={b}" for a, b in m.items()))
EOF
done
cd "$here"
