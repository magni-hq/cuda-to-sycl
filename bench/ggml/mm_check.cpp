// MUL_MAT of a quantized weight against f32 activations on the CUDA backend
// (nvcc or cu2sycl's translation) vs the CPU backend, for shapes that
// test-backend-ops does not cover: model-sized K and batches of 16-512
// columns (the MMQ path with large J tiles).  Same error measure as
// test-backend-ops (normalized MSE, threshold 5e-4).
//
//   g++ -O2 -std=c++17 mm_check.cpp -I<ggml/include> -L<bin> -lggml -lggml-base -o mm_check
//   ./mm_check [types=q4_K,q6_K,...] [n=16,32,64,...]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::vector<float> run(ggml_backend_t be, ggml_type type, int m, int k, int n,
                              const std::vector<uint8_t> &qa, const std::vector<float> &fb) {
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *a = ggml_new_tensor_2d(ctx, type, k, m);
    ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor *c = ggml_mul_mat(ctx, a, b);
    ggml_cgraph *g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, c);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(a, qa.data(), 0, qa.size());
    ggml_backend_tensor_set(b, fb.data(), 0, fb.size() * sizeof(float));
    ggml_backend_graph_compute(be, g);
    std::vector<float> out((size_t)m * n);
    ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static std::vector<std::string> split(const std::string &s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');) v.push_back(x);
    return v;
}

int main(int argc, char **argv) {
    std::string types = argc > 1 ? argv[1] : "q4_0,q4_K,q5_K,q6_K,q8_0";
    std::string ns = argc > 2 ? argv[2] : "1,8,16,24,32,48,64,128,512";
    // (MM_OUTLIERS=1: activations with outlier channels, as in Llama's residual stream)
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!gpu || !cpu) {
        std::printf("FAIL no CUDA0 or CPU backend\n");
        return 1;
    }
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    if (const char *file = std::getenv("MM_FILE")) {
        // replay one op dumped by op_trace (OP_TRACE_DUMP): real weights and
        // activations, the first n columns for each n
        FILE *f = std::fopen(file, "rb");
        int64_t hdr[4];
        if (!f || std::fread(hdr, sizeof(hdr), 1, f) != 1) return 2;
        const ggml_type type = (ggml_type)hdr[0];
        const int k = (int)hdr[1], m = (int)hdr[2], ncols = (int)hdr[3];
        std::vector<uint8_t> qa(ggml_row_size(type, k) * m);
        std::vector<float> all((size_t)k * ncols);
        if (std::fread(qa.data(), 1, qa.size(), f) != qa.size() ||
            std::fread(all.data(), sizeof(float), all.size(), f) != all.size()) return 3;
        std::fclose(f);
        // MM_PATCH (q4_K only, to see which part of the format triggers a failure):
        //   zero_min: dmin = 0;  flat_scales: all 6-bit scales and mins = 1;  half_k: activations k >= K/2 = 0
        if (const char *patch = std::getenv("MM_PATCH")) {
            const size_t bs = ggml_type_size(type);
            size_t sub_d = 0, nblk = 0;
            for (size_t off = 0; type == GGML_TYPE_Q4_K && off + bs <= qa.size(); off += bs) {
                uint16_t dbits;
                std::memcpy(&dbits, &qa[off], 2);
                ++nblk;
                sub_d += (dbits & 0x7C00) == 0 && (dbits & 0x03FF) != 0;   // fp16 subnormal d
                if (!std::strcmp(patch, "scale_d") && (dbits & 0x7FFF) != 0) {
                    // d * 16: renormalizes subnormal halves (exponent field +4 / mantissa shift)
                    const float dv = ggml_fp16_to_fp32(dbits) * 16.0f;
                    const ggml_fp16_t nb = ggml_fp32_to_fp16(dv);
                    std::memcpy(&qa[off], &nb, 2);
                }
                if (!std::strcmp(patch, "zero_min")) std::memset(&qa[off + 2], 0, 2);
                if (!std::strcmp(patch, "flat_scales")) {
                    uint8_t *sc = &qa[off + 4];   // 12 bytes: 8 x (6-bit scale, 6-bit min)
                    for (int q = 0; q < 8; ++q) sc[q] = 1;                 // low 6 bits = 1 (scales 0-3, mins 0-3)
                    for (int q = 8; q < 12; ++q) sc[q] = 0x11;             // low nibbles of scales/mins 4-7 = 1
                }
            }
            if (type == GGML_TYPE_Q4_K) std::printf("  q4_K blocks with subnormal d: %zu of %zu\n", sub_d, nblk);
            if (!std::strcmp(patch, "half_k"))
                for (int j = 0; j < ncols; ++j)
                    for (int c = k / 2; c < k; ++c) all[(size_t)j * k + c] = 0.0f;
            // activation patches: rand_act (uniform +-1), scale_half / scale_two, distinct (columns made unique)
            if (!std::strcmp(patch, "rand_act")) for (float &x : all) x = u(rng);
            if (!std::strcmp(patch, "scale_half")) for (float &x : all) x *= 0.5f;
            if (!std::strcmp(patch, "scale_two")) for (float &x : all) x *= 2.0f;
            if (!std::strcmp(patch, "distinct"))
                for (int j = 0; j < ncols; ++j)
                    for (int c = 0; c < k; ++c) all[(size_t)j * k + c] *= 1.0f + 0.01f * ((j * 31 + c) % 17);
        }
        int bad = 0;
        for (const std::string &nstr : split(ns)) {
            const int n = std::min(std::atoi(nstr.c_str()), ncols);
            std::vector<float> fb(all.begin(), all.begin() + (size_t)k * n);
            const std::vector<float> rc = run(cpu, type, m, k, n, qa, fb);
            const std::vector<float> rg = run(gpu, type, m, k, n, qa, fb);
            double err = 0, ref = 0;
            int worst_col = -1;
            double worst = 0;
            for (int j = 0; j < n; ++j) {
                double e = 0;
                for (int i = 0; i < m; ++i) {
                    const size_t x = (size_t)j * m + i;
                    e += (double)(rg[x] - rc[x]) * (rg[x] - rc[x]);
                    ref += (double)rc[x] * rc[x];
                }
                err += e;
                if (e > worst) { worst = e; worst_col = j; }
            }
            const double nmse = err / (ref > 0 ? ref : 1);
            const bool ok = nmse < 5e-4;
            bad += !ok;
            if (!ok && std::getenv("MM_DETAIL")) {
                // where the wrong outputs are: per column count, row pattern, worst elements
                std::vector<std::pair<double, size_t>> errs;
                for (size_t x = 0; x < rg.size(); ++x) {
                    const double d = std::fabs(rg[x] - rc[x]);
                    if (d > 0.05 * (std::fabs(rc[x]) + 0.05)) errs.push_back({d, x});
                }
                std::sort(errs.rbegin(), errs.rend());
                std::vector<int> per_col(n), per_row128(m / 128 + 1), per_rowmod(16);
                for (auto &e : errs) {
                    per_col[e.second / m]++;
                    per_row128[(e.second % m) / 128]++;
                    per_rowmod[(e.second % m) % 16]++;
                }
                std::printf("  wrong elements: %zu of %zu\n  per column:", errs.size(), rg.size());
                for (int j = 0; j < n; ++j) std::printf(" %d", per_col[j]);
                std::printf("\n  per 128-row tile:");
                for (size_t i = 0; i < per_row128.size(); ++i) std::printf(" %d", per_row128[i]);
                std::printf("\n  per row mod 16:");
                for (int i = 0; i < 16; ++i) std::printf(" %d", per_rowmod[i]);
                std::printf("\n");
                for (size_t q = 0; q < errs.size() && q < 12; ++q) {
                    const size_t x = errs[q].second;
                    std::printf("  row %zu col %zu gpu %.5g cpu %.5g\n", x % m, x / m, rg[x], rc[x]);
                }
            }
            std::printf("FILE %s m=%d k=%d n=%d nmse=%.3g worst_col=%d %s\n", ggml_type_name(type), m, k, n, nmse,
                        worst_col, ok ? "OK" : "FAIL");
        }
        std::printf("%s %d failing\n", bad ? "FAIL" : "OK", bad);
        return bad ? 1 : 0;
    }
    const int shapes[][2] = {{4096, 4096}, {1024, 4096}, {4096, 14336}};  // (m, k)
    int bad = 0;
    for (const std::string &tn : split(types)) {
        ggml_type type = GGML_TYPE_COUNT;
        for (int t = 0; t < GGML_TYPE_COUNT; ++t)
            if (ggml_type_name((ggml_type)t) && tn == ggml_type_name((ggml_type)t)) type = (ggml_type)t;
        if (type == GGML_TYPE_COUNT) {
            std::printf("unknown type %s\n", tn.c_str());
            continue;
        }
        for (const auto &sh : shapes) {
            const int m = sh[0], k = sh[1];
            std::vector<float> fa((size_t)m * k);
            // MM_TINY=1: weights of magnitude ~2e-3, so K-quant fp16 block scales
            // are subnormal (< 2^-14) as in real models; uniform +-1 data never
            // produces them, which hid an fp16 flush-to-zero bug
            const float wscale = std::getenv("MM_TINY") ? 2e-3f : 1.0f;
            for (float &x : fa) x = u(rng) * wscale;
            std::vector<uint8_t> qa(ggml_row_size(type, k) * m);
            ggml_quantize_chunk(type, fa.data(), qa.data(), 0, m, k, nullptr);
            if (std::getenv("MM_TINY") && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
                size_t sub = 0, nb = 0;
                for (size_t off = 0; off < qa.size(); off += ggml_type_size(type), ++nb) {
                    uint16_t d;
                    std::memcpy(&d, &qa[off], 2);
                    sub += (d & 0x7C00) == 0 && (d & 0x03FF) != 0;
                }
                std::printf("  %s m=%d k=%d: %zu of %zu blocks with subnormal fp16 d\n", tn.c_str(), m, k, sub, nb);
            }
            for (const std::string &nstr : split(ns)) {
                const int n = std::atoi(nstr.c_str());
                std::vector<float> fb((size_t)k * n);
                for (float &x : fb) x = u(rng);
                // LLM activations: a few channels carry outliers 50-100x the rest
                if (std::getenv("MM_OUTLIERS"))
                    for (int j = 0; j < n; ++j)
                        for (int c = 0; c < k; c += 97) fb[(size_t)j * k + c] *= 50.0f + (c % 51);
                const std::vector<float> rc = run(cpu, type, m, k, n, qa, fb);
                const std::vector<float> rg = run(gpu, type, m, k, n, qa, fb);
                double err = 0, ref = 0;
                for (size_t i = 0; i < rc.size(); ++i) {
                    err += (double)(rg[i] - rc[i]) * (rg[i] - rc[i]);
                    ref += (double)rc[i] * rc[i];
                }
                const double nmse = err / (ref > 0 ? ref : 1);
                const bool ok = nmse < 5e-4 && std::isfinite(nmse);
                bad += !ok;
                std::printf("MUL_MAT type_a=%s m=%d k=%d n=%d nmse=%.3g %s\n", tn.c_str(), m, k, n, nmse, ok ? "OK" : "FAIL");
                std::fflush(stdout);
            }
        }
    }
    std::printf("%s %d failing\n", bad ? "FAIL" : "OK", bad);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return bad ? 1 : 0;
}
