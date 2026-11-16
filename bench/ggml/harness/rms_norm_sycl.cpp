// rms_norm: 512 rows x 4096 cols f32, through ggml-sycl's rms_norm_f32_sycl.
int main(int argc, char ** argv) {
    const int ncols = 4096, nrows = 512;
    const float eps = 1e-5f;
    const size_t n = (size_t) ncols * nrows;
    sycl::queue & q = harness_queue();
    std::vector<float> hx(n), hy(n);
    for (auto & v : hx) v = harness_uniform();
    float * x = sycl::malloc_device<float>(n, q);
    float * dst = sycl::malloc_device<float>(n, q);
    q.memcpy(x, hx.data(), n * sizeof(float)).wait();
    auto launch = [&] {
        rms_norm_f32_sycl(x, dst, ncols, nrows, 1, 1, 1, ncols, (int64_t) n, (int64_t) n,
                          1, ncols, (int64_t) n, (int64_t) n, eps, &q, 0);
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
    return 0;
}
