// quantize f32 -> q8_1, 512 x 4096, through ggml-sycl's quantize_row_q8_1_sycl.
int main(int argc, char ** argv) {
    const int kx = 4096, ky = 512;
    const size_t n = (size_t) kx * ky, nb = n / QK8_1;
    sycl::queue & q = harness_queue();
    std::vector<float> hx(n);
    std::vector<block_q8_1> hy(nb);
    for (auto & v : hx) v = 4.0f * harness_uniform();
    float * x = sycl::malloc_device<float>(n, q);
    block_q8_1 * vy = sycl::malloc_device<block_q8_1>(nb, q);
    q.memcpy(x, hx.data(), n * sizeof(float)).wait();
    auto launch = [&] { quantize_row_q8_1_sycl<quantize_q8_1>(x, vy, kx, ky, kx, &q); };
    launch();
    q.memcpy(hy.data(), vy, nb * sizeof(block_q8_1)).wait();
    harness_write("out.bin", hy.data(), nb * sizeof(block_q8_1));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) launch();
    q.wait();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) launch();
    q.wait();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    sycl::free(x, q);
    sycl::free(vy, q);
    return 0;
}
