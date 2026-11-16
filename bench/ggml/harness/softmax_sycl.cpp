// soft_max: same problem through ggml-sycl's soft_max_f32_sycl.
int main(int argc, char ** argv) {
    const int ncols = 4096, ntok = 128, nhead = 32;
    const size_t n = (size_t) ncols * ntok * nhead, nm = (size_t) ncols * ntok;
    sycl::queue & q = harness_queue();
    std::vector<float> hx(n), hy(n);
    std::vector<sycl::half> hm(nm);
    for (auto & v : hx) v = 8.0f * harness_uniform();
    for (int t = 0; t < ntok; ++t)
        for (int c = 0; c < ncols; ++c) hm[(size_t) t * ncols + c] = sycl::half(c <= ncols - ntok + t ? 0.0f : -INFINITY);
    soft_max_params p = {};
    p.nheads = nhead; p.n_head_log2 = 32; p.ncols = ncols; p.nrows_x = ntok * nhead; p.nrows_y = ntok;
    p.ne00 = ncols; p.ne01 = ntok; p.ne02 = nhead; p.ne03 = 1;
    p.nb11 = ncols * sizeof(sycl::half); p.nb12 = p.nb11 * ntok; p.nb13 = p.nb12;
    p.ne12 = 1; p.ne13 = 1; p.scale = 0.08838834764f; p.max_bias = 0.0f; p.m0 = 1.0f; p.m1 = 1.0f;
    float * x = sycl::malloc_device<float>(n, q);
    float * dst = sycl::malloc_device<float>(n, q);
    sycl::half * mask = sycl::malloc_device<sycl::half>(nm, q);
    q.memcpy(x, hx.data(), n * sizeof(float)).wait();
    q.memcpy(mask, hm.data(), nm * sizeof(sycl::half)).wait();
    auto launch = [&] { soft_max_f32_sycl<sycl::half>(x, mask, nullptr, dst, p, &q, 0); };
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
    sycl::free(mask, q);
    return 0;
}
