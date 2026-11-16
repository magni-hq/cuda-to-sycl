// rope (normal mode, f32): 512 tokens x 32 heads x head_dim 128, base 10000,
// through ggml-cuda's rope_norm_cuda.
static void launch(const float * x, float * dst, const int32_t * pos) {
    const int ne00 = 128, ne01 = 32, ne02 = 512;
    const int s01 = ne00, s02 = ne00 * ne01, s03 = s02 * ne02;
    const rope_corr_dims corr_dims = {{0.0f, 0.0f}};
    rope_norm_cuda<true, float, float>(x, dst, ne00, ne01, ne02, s01, s02, s03, s01, s02, s03, ne00, 0, ne01 * ne02,
                                       pos, 1.0f, 10000.0f, 0.0f, 1.0f, corr_dims, nullptr, nullptr, 0, false, 0);
}

int main(int argc, char ** argv) {
    const int ne00 = 128, ne01 = 32, ne02 = 512;
    const size_t n = (size_t) ne00 * ne01 * ne02;
    std::vector<float> hx(n), hy(n);
    std::vector<int32_t> hp(ne02);
    for (auto & v : hx) v = harness_uniform();
    for (int i = 0; i < ne02; ++i) hp[i] = 3000 + i;
    float *x, *dst;
    int32_t * pos;
    cudaMalloc((void **) &x, n * sizeof(float));
    cudaMalloc((void **) &dst, n * sizeof(float));
    cudaMalloc((void **) &pos, ne02 * sizeof(int32_t));
    cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(pos, hp.data(), ne02 * sizeof(int32_t), cudaMemcpyHostToDevice);
    launch(x, dst, pos);
    cudaMemcpy(hy.data(), dst, n * sizeof(float), cudaMemcpyDeviceToHost);
    harness_write("out.bin", hy.data(), n * sizeof(float));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) launch(x, dst, pos);
    cudaDeviceSynchronize();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) launch(x, dst, pos);
    cudaDeviceSynchronize();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    cudaFree(x);
    cudaFree(dst);
    cudaFree(pos);
    return 0;
}
