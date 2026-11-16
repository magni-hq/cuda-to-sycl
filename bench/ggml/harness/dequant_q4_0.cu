// dequantize q4_0 -> f32 for a 4096 x 4096 weight matrix, through ggml-cuda's
// dequantize_row_q4_0_cuda (the to-fp32 path used ahead of cuBLAS GEMMs).
int main(int argc, char ** argv) {
    const int64_t k = 4096LL * 4096;
    const size_t nb = k / QK4_0;
    std::vector<block_q4_0> hq(nb);
    std::vector<float> hy(k);
    for (auto & b : hq) {
        b.d = __float2half(0.01f * harness_uniform());
        for (auto & v : b.qs) v = (uint8_t) (harness_uniform() * 128.0f + 128.0f);
    }
    block_q4_0 * vx;
    float * y;
    cudaMalloc((void **) &vx, nb * sizeof(block_q4_0));
    cudaMalloc((void **) &y, k * sizeof(float));
    cudaMemcpy(vx, hq.data(), nb * sizeof(block_q4_0), cudaMemcpyHostToDevice);
    dequantize_row_q4_0_cuda<float>(vx, y, k, 0);
    cudaMemcpy(hy.data(), y, k * sizeof(float), cudaMemcpyDeviceToHost);
    harness_write("out.bin", hy.data(), k * sizeof(float));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) dequantize_row_q4_0_cuda<float>(vx, y, k, 0);
    cudaDeviceSynchronize();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) dequantize_row_q4_0_cuda<float>(vx, y, k, 0);
    cudaDeviceSynchronize();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    cudaFree(vx);
    cudaFree(y);
    return 0;
}
