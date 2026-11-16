// rope (normal mode, f32): same problem through ggml-sycl's rope_norm_sycl.
int main(int argc, char ** argv) {
    const int ne00 = 128, ne01 = 32, ne02 = 512;
    const int s01 = ne00, s02 = ne00 * ne01, s03 = s02 * ne02;
    const size_t n = (size_t) ne00 * ne01 * ne02;
    sycl::queue & q = harness_queue();
    std::vector<float> hx(n), hy(n);
    std::vector<int32_t> hp(ne02);
    for (auto & v : hx) v = harness_uniform();
    for (int i = 0; i < ne02; ++i) hp[i] = 3000 + i;
    float * x = sycl::malloc_device<float>(n, q);
    float * dst = sycl::malloc_device<float>(n, q);
    int32_t * pos = sycl::malloc_device<int32_t>(ne02, q);
    q.memcpy(x, hx.data(), n * sizeof(float)).wait();
    q.memcpy(pos, hp.data(), ne02 * sizeof(int32_t)).wait();
    const rope_corr_dims corr_dims = {{0.0f, 0.0f}};
    auto launch = [&] {
        rope_norm_sycl<true, float, float>(x, dst, ne00, ne01, ne02, s01, s02, s03, s01, s02, s03, ne00, 0, ne01 * ne02,
                                           pos, 1.0f, 10000.0f, 0.0f, 1.0f, corr_dims, nullptr, nullptr, 0, &q);
    };
    launch();
    q.memcpy(hy.data(), dst, n * sizeof(float)).wait();
    harness_write("out.bin", hy.data(), n * sizeof(float));
    const int iters = harness_iters(argc, argv);
    for (int i = 0; i < 10; ++i) launch();
    q.wait();
    const double t0 = harness_now_us();
    for (int i = 0; i < iters; ++i) launch();
    q.wait();
    printf("time_us=%.3f\n", (harness_now_us() - t0) / iters);
    sycl::free(x, q);
    sycl::free(dst, q);
    sycl::free(pos, q);
    return 0;
}
