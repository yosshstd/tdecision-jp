// Minimal C ABI for the pinned llama.cpp. One independent text prompt per decode.
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int D = 2560, K = 3;
thread_local std::string last_error;
void check(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class F> int guard(F f) {
    try { f(); return 0; }
    catch (const std::exception & e) { last_error = e.what(); return -1; }
    catch (...) { last_error = "native error"; return -1; }
}
struct Session {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    ~Session() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};
void backend() {
    static const bool init = [] { llama_backend_init(); return true; }();
    (void)init;
}
}

extern "C" const char * jp_error() { return last_error.c_str(); }

extern "C" int jp_open(const char * file, int layers, int len, Session ** out) {
    return guard([&] {
        backend();
        auto s = std::make_unique<Session>();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = layers;
        check(!layers || llama_supports_gpu_offload(), "No GPU backend. Check CUDA or set --layers 0.");
        s->model = llama_model_load_from_file(file, mp);
        check(s->model, "GGUF load failed");
        check(llama_model_n_embd(s->model) == D && llama_model_n_embd_out(s->model) == D &&
              llama_model_n_layer(s->model) == 32, "expected T-Decision-1-4B");
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = len;
        cp.n_seq_max = cp.n_outputs_max = 1;
        cp.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.flash_attn_type = layers ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.embeddings = false; // do not materialize sequence x vocabulary
        s->ctx = llama_init_from_model(s->model, cp);
        check(s->ctx && llama_get_memory(s->ctx), "context init failed, reduce --layers");
        check(!llama_get_causal_attn(s->ctx), "full attention must be bidirectional");
        // In models/qwen35.cpp h_nextn is the final RMS-normalized input to output.weight.
        llama_set_embeddings_nextn(s->ctx, true, true);
        s->batch = llama_batch_ext_init(s->ctx);
        check(s->batch, "batch init failed");
        *out = s.release();
    });
}
extern "C" void jp_close(Session * s) { delete s; }

extern "C" int jp_forward(Session * s, const int32_t * ids, int n, const int32_t * codes,
                           float * hidden, float * logits) {
    return guard([&] {
        check(n > 0 && (unsigned)n <= llama_n_ubatch(s->ctx), "prompt must fit one ubatch");
        int vocab = llama_vocab_n_tokens(llama_model_get_vocab(s->model));
        llama_memory_clear(llama_get_memory(s->ctx), true);
        llama_batch_ext_clear(s->batch);
        for (int i = 0; i < n; ++i) {
            check(ids[i] >= 0 && ids[i] < vocab, "token out of range");
            check(llama_batch_ext_add_token(s->batch, 0, ids[i]) == i, "batch add failed");
            check(llama_batch_ext_set_pos(s->batch, i, &i), "position failed");
            check(llama_batch_ext_set_output_logits(s->batch, i, i == n - 1), "logit selection failed");
        }
        check(llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch) == 0, "decode failed");
        const float * z = llama_get_logits_ith(s->ctx, -1);
        const float * h = llama_get_embeddings_nextn_ith(s->ctx, -1);
        check(z && h, "missing logits or readout");
        std::copy_n(h, D, hidden);
        for (int j = 0; j < K; ++j) {
            check(codes[j] >= 0 && codes[j] < vocab, "label token outside vocabulary");
            logits[j] = z[codes[j]];
        }
    });
}
