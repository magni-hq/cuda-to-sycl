# Mandelbulb

A CUDA program that renders a turning Mandelbulb, one pixel per thread. It is the picture at the top of the
[main README](../../README.md).

```bash
cu2sycl mandelbulb.cu -o out

# NVIDIA GPU (open-source DPC++); for Intel use: icpx -fsycl -O3 -I out/include out/mandelbulb.cpp -o mandelbulb
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda \
        -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_89 \
        -O3 -I out/include out/mandelbulb.cpp -o mandelbulb

./mandelbulb frames.raw
ffmpeg -f rawvideo -pix_fmt rgba -s 1280x720 -r 30 -i frames.raw mandelbulb.mp4
```

On an NVIDIA L4, the nvcc build and the translation each took about a second for all 240 frames, and 99.93% of the 221
million pixels are identical. Of the rest, 949 differ by more than 8 of 255 levels in a color channel. We have only run
it on the NVIDIA card.
