// quantize f32 activations -> q8_1 for 512 tokens x 4096, the per-matmul step
// ahead of ggml's quantized mat-vec / mat-mat kernels.  Launch config as
// ggml-cuda's quantize_row_q8_1_cuda (its PDL launch wrapper replaced by <<<>>>).
static void launch(const float * x, void * vy, int64_t ne00, int64_t ne1) {
    const uint3 ne2_fastdiv = init_fastdiv_values(1);
    const int64_t block_num_x = (ne00 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, 0>>>(x, vy, ne00, ne00, ne00 * ne1, ne00 * ne1, ne00, (uint32_t) ne1,
                                                    ne2_fastdiv);
}

int main(int argc, char ** argv) {
    const int64_t ne00 = 4096, ne1 = 512;
    const size_t n = ne00 * ne1, nb = n / QK8_1;
    std::vector<float> hx(n);
    std::vector<block_q8_1> hy(nb);
    for (auto & v : hx) v = 4.0f * harness_uniform();
    float * x;
    block_q8_1 * vy;
    cudaMalloc((void **) &x, n * sizeof(float));
    cudaMalloc((void **) &vy, nb * sizeof(block_q8_1));
    cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    launch(x, vy, ne00, ne1);
    cudaMemcpy(hy.data(), vy, nb * sizeof(block_q8_1), cudaMemcpyDeviceToHost);
    harness_write("out.bin", hy.data(), nb * sizeof(block_q8_1));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) launch(x, vy, ne00, ne1);
    cudaDeviceSynchronize();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) launch(x, vy, ne00, ne1);
    cudaDeviceSynchronize();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    cudaFree(x);
    cudaFree(vy);
    return 0;
}
