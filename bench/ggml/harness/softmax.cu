// soft_max: attention scores for 128 tokens x 32 heads over a 4096-entry KV
// cache, f16 causal-style mask, scale 1/sqrt(128).  Launch config as
// ggml-cuda's soft_max_f32_cuda picks it (shared-memory path, ncols = 4096).
static void launch(const float * x, const half * mask, float * dst, const soft_max_params & p) {
    int nth = WARP_SIZE;
    while (nth < p.ncols && nth < CUDA_SOFT_MAX_BLOCK_SIZE) nth *= 2;
    const dim3 block_dims(nth, 1, 1);
    const dim3 block_nums(p.ne01, p.ne02, p.ne03);
    const size_t nbytes_shared = (GGML_PAD(p.ncols, WARP_SIZE) + WARP_SIZE) * sizeof(float);
    launch_soft_max_kernels<32, 64, 128, 256, 512, 1024, 2048, 4096>(x, mask, nullptr, dst, p, 0, block_dims,
                                                                      block_nums, nbytes_shared);
}

int main(int argc, char ** argv) {
    const int ncols = 4096, ntok = 128, nhead = 32;
    const size_t n = (size_t) ncols * ntok * nhead, nm = (size_t) ncols * ntok;
    std::vector<float> hx(n), hy(n);
    std::vector<half> hm(nm);
    for (auto & v : hx) v = 8.0f * harness_uniform();
    for (int t = 0; t < ntok; ++t)
        for (int c = 0; c < ncols; ++c) hm[(size_t) t * ncols + c] = __float2half(c <= ncols - ntok + t ? 0.0f : -INFINITY);
    soft_max_params p = {};
    p.nheads = nhead; p.n_head_log2 = 32; p.ncols = ncols; p.nrows_x = ntok * nhead; p.nrows_y = ntok;
    p.ne00 = ncols; p.ne01 = ntok; p.ne02 = nhead; p.ne03 = 1;
    p.nb11 = ncols * sizeof(half); p.nb12 = p.nb11 * ntok; p.nb13 = p.nb12;
    p.ne12 = 1; p.ne13 = 1; p.scale = 0.08838834764f; p.max_bias = 0.0f; p.m0 = 1.0f; p.m1 = 1.0f;
    float *x, *dst;
    half * mask;
    cudaMalloc((void **) &x, n * sizeof(float));
    cudaMalloc((void **) &dst, n * sizeof(float));
    cudaMalloc((void **) &mask, nm * sizeof(half));
    cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(mask, hm.data(), nm * sizeof(half), cudaMemcpyHostToDevice);
    launch(x, mask, dst, p);
    cudaMemcpy(hy.data(), dst, n * sizeof(float), cudaMemcpyDeviceToHost);
    harness_write("out.bin", hy.data(), n * sizeof(float));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) launch(x, mask, dst, p);
    cudaDeviceSynchronize();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) launch(x, mask, dst, p);
    cudaDeviceSynchronize();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    cudaFree(x);
    cudaFree(dst);
    cudaFree(mask);
    return 0;
}
