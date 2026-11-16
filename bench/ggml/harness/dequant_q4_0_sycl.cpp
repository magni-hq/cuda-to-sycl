// dequantize q4_0 -> f32, 4096 x 4096, through ggml-sycl's dequantize_row_q4_0_sycl.
int main(int argc, char ** argv) {
    const int64_t k = 4096LL * 4096;
    const size_t nb = k / QK4_0;
    sycl::queue & q = harness_queue();
    std::vector<block_q4_0> hq(nb);
    std::vector<float> hy(k);
    for (auto & b : hq) {
        b.d = sycl::half(0.01f * harness_uniform());
        for (auto & v : b.qs) v = (uint8_t) (harness_uniform() * 128.0f + 128.0f);
    }
    block_q4_0 * vx = sycl::malloc_device<block_q4_0>(nb, q);
    float * y = sycl::malloc_device<float>(k, q);
    q.memcpy(vx, hq.data(), nb * sizeof(block_q4_0)).wait();
    dequantize_row_q4_0_sycl<float>(vx, y, k, &q);
    q.memcpy(hy.data(), y, k * sizeof(float)).wait();
    harness_write("out.bin", hy.data(), k * sizeof(float));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) dequantize_row_q4_0_sycl<float>(vx, y, k, &q);
    q.wait();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) dequantize_row_q4_0_sycl<float>(vx, y, k, &q);
    q.wait();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    sycl::free(vx, q);
    sycl::free(y, q);
    return 0;
}
