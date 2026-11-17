#!/bin/sh
# Full SASS + PTX of matching kernels from the translated backend (cwd) and the
# nvcc build, written to /vol/sass/<tag>/ for download.
# $1 tag, $2 SYCL name pattern, $3 CUDA name pattern
TAG=$1; SP=$2; CP=$3
OUT=/vol/sass/$TAG; mkdir -p $OUT
SYCL_DUMP_IMAGES=1 timeout 300 ../bin/llama-bench -m "$MODEL" -ngl 99 -p 0 -n 2 -r 1 >/dev/null 2>&1
f=$(grep -l "$SP" sycl_nvptx64*.bin | head -1)
cuobjdump -sass "$f" | awk -v p="$SP" '/Function : /{on = ($0 ~ p); n += on} on && n == 1' > $OUT/sycl.sass
cuobjdump -ptx "$f" > $OUT/sycl.ptx
cuobjdump -sass /vol/backends/cuda/libggml-cuda.so | awk -v p="$CP" '/Function : /{on = ($0 ~ p); n += on} on && n == 1' > $OUT/cuda.sass
wc -l $OUT/*
