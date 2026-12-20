# Chip

A CUDA renderer that draws the 3D scenes of the cu2sycl launch film, one pixel per thread. Scene 0 is the picture at the top
of the [main README](../../README.md).

```bash
cu2sycl chip.cu -o out

# NVIDIA GPU (open-source DPC++); for Intel use: icpx -fsycl -O3 -I out/include out/chip.cpp -o chip
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda \
        -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_89 \
        -O3 -I out/include out/chip.cpp -o chip

# scene (0 chip, 1 gate, 2 blocks), square camera (0 or 1), width, height, samples per side, first and last frame,
# blocks lit on each board of scene 2, output file
./chip 0 1 720 720 2 0 150 238 169 frames.raw
ffmpeg -f rawvideo -pix_fmt rgba -s 720x720 -r 30 -i frames.raw chip.mp4
```

With those arguments on an NVIDIA L4, the nvcc build took 2.4 s and the translation 1.7 s (one run each). Of the 78 million
pixels, 97.8% are identical and 99.9% are within 8 of 255 levels in every color channel. We have only run it on the NVIDIA card.
