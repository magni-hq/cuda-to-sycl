// rms_norm: 512 rows x 4096 cols f32 (a Llama-7B prefill batch).  Launch
// config as ggml-cuda's rms_norm_f32_dispatch picks it for contiguous f32
// rows with ncols % 4 == 0 and ncols / 4 <= 1024: RMS_NORM_LAUNCH(1024, 1, true).
static void launch(const float * x, float * dst, int ncols, int nrows, float eps) {
    const dim3 blocks_num(nrows, 1, 1);
    const dim3 block_dims(1024, 1, 1);
    rms_norm_f32<float, 1024, 1, true><<<blocks_num, block_dims, 32 * sizeof(float), 0>>>(
        x, dst, ncols, 1, 1, ncols, (int64_t) ncols * nrows, (int64_t) ncols * nrows, eps);
}

int main(int argc, char ** argv) {
    const int ncols = 4096, nrows = 512;
    const float eps = 1e-5f;
    const size_t n = (size_t) ncols * nrows;
    std::vector<float> hx(n), hy(n);
    for (auto & v : hx) v = harness_uniform();
    float *x, *dst;
    cudaMalloc((void **) &x, n * sizeof(float));
    cudaMalloc((void **) &dst, n * sizeof(float));
    cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    launch(x, dst, ncols, nrows, eps);
    cudaMemcpy(hy.data(), dst, n * sizeof(float), cudaMemcpyDeviceToHost);
    harness_write("out.bin", hy.data(), n * sizeof(float));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) launch(x, dst, ncols, nrows, eps);
    cudaDeviceSynchronize();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) launch(x, dst, ncols, nrows, eps);
    cudaDeviceSynchronize();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    cudaFree(x);
    cudaFree(dst);
    return 0;
}
