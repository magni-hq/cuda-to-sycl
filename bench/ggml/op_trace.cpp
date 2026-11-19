// Per-op output statistics of one llama.cpp forward pass (a batch of N
// tokens), through the scheduler's eval callback: run once per backend
// (nvcc build, cu2sycl translation) and diff the traces to find the first op
// whose output diverges.
//
//   g++ -O2 -std=c++17 op_trace.cpp -I<llama/include> -I<ggml/include> -L<bin> -lllama -lggml -lggml-base -o op_trace
//   ./op_trace model.gguf [n_tokens=64] > trace.tsv
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_index = 0;

static bool cb(struct ggml_tensor *t, bool ask, void *) {
    if (ask) return true;  // observe every node
    if (t->op == GGML_OP_MUL_MAT && std::getenv("OP_TRACE_SRC")) {
        const ggml_tensor *a = t->src[0], *b = t->src[1];
        std::fprintf(stderr, "#%d %s a=%s[%lld,%lld] b=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] contig=%d view=%s params=[%d,%d,%d,%d]\n",
                     g_index, t->name, ggml_type_name(a->type), (long long)a->ne[0], (long long)a->ne[1],
                     ggml_type_name(b->type), (long long)b->ne[0], (long long)b->ne[1], (long long)b->ne[2],
                     (long long)b->ne[3], b->nb[0], b->nb[1], b->nb[2], b->nb[3], (int)ggml_is_contiguous(b),
                     b->view_src ? b->view_src->name : "-", t->op_params[0], t->op_params[1], t->op_params[2],
                     t->op_params[3]);
    }
    if (t->op == GGML_OP_MUL_MAT && std::getenv("OP_TRACE_DUMP") && !std::strcmp(t->name, std::getenv("OP_TRACE_DUMP"))) {
        // the op's operands, for replaying it alone (mm_check MM_FILE=...)
        const ggml_tensor *a = t->src[0], *b = t->src[1];
        std::vector<uint8_t> ab(ggml_nbytes(a)), bb(ggml_nbytes(b));
        ggml_backend_tensor_get(a, ab.data(), 0, ab.size());
        ggml_backend_tensor_get(b, bb.data(), 0, bb.size());
        FILE *f = std::fopen("/tmp/mm_dump.bin", "wb");
        int64_t hdr[4] = {a->type, a->ne[0], a->ne[1], b->ne[1]};
        std::fwrite(hdr, sizeof(hdr), 1, f);
        std::fwrite(ab.data(), 1, ab.size(), f);
        std::fwrite(bb.data(), 1, bb.size(), f);
        std::fclose(f);
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    const int64_t n = ggml_nelements(t);
    std::vector<float> v(n);
    ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
    double s = 0, sa = 0, sw = 0;  // sw: position-weighted, catches permuted outputs
    int bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float x = v[i];
        if (!std::isfinite(x)) { ++bad; continue; }
        s += x;
        sa += std::fabs(x);
        sw += x * (double)((i * 7919) % 1009);
    }
    std::printf("%d\t%s\t%s\t%lld\t%.6g\t%.6g\t%d\t%.6g\t%.6g\t%.6g\n", g_index++, t->name, ggml_op_desc(t), (long long)n, s,
                sa / (n ? n : 1), bad, n ? v[0] : 0.0f, n > 1 ? v[n - 1] : 0.0f, sw / (n ? n : 1));
    return true;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const int ntok = argc > 2 ? std::atoi(argv[2]) : 64;
    ggml_backend_load_all();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = ntok;
    cp.n_ubatch = ntok;
    cp.cb_eval = cb;
    if (std::getenv("OP_TRACE_NO_FA")) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval_user_data = nullptr;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const char *text =
        "The quick brown fox jumps over the lazy dog. In the beginning the universe was created. This has made a lot "
        "of people very angry and been widely regarded as a bad move. Many were increasingly of the opinion that "
        "they had all made a big mistake in coming down from the trees in the first place.";
    std::vector<llama_token> toks(1024);
    int nt = llama_tokenize(vocab, text, (int)std::strlen(text), toks.data(), (int)toks.size(), true, false);
    if (nt <= 1) return 4;
    toks.resize(nt);
    while ((int)toks.size() < ntok) toks.push_back(toks[1 + toks.size() % (nt - 1)]);  // repeat the text
    toks.resize(ntok);
    llama_batch b = llama_batch_get_one(toks.data(), ntok);
    if (llama_decode(ctx, b)) return 5;
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
