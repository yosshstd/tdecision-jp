// Inspect and encode independent rows without allocating the model on the CPU.
#include "ggml.h"
#include "gguf.h"
#include <cstdint>
#include <cstring>
#include <memory>

extern "C" int jp_layout(const char * path, int64_t * result) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> f(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!f) return -1;
    auto id = gguf_find_tensor(f.get(), "output.weight");
    if (id < 0 || gguf_find_tensor(f.get(), "output.bias") >= 0) return -2;
    auto ne = gguf_get_tensor_ne(f.get(), id);
    auto t = gguf_get_tensor_type(f.get(), id);
    if (ne[0] != 2560 || ne[1] != 248320 || ne[2] != 1 || ne[3] != 1) return -3;
    if (t != GGML_TYPE_Q6_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q4_K &&
        t != GGML_TYPE_Q8_0 && t != GGML_TYPE_F16 && t != GGML_TYPE_F32 &&
        t != GGML_TYPE_BF16) return -4;
    result[0] = gguf_get_data_offset(f.get()) + gguf_get_tensor_offset(f.get(), id);
    result[1] = ggml_row_size(t, ne[0]);
    result[2] = t;
    if (gguf_get_tensor_size(f.get(), id) != size_t(ne[1] * result[1])) return -5;
    return 0;
}
extern "C" int jp_codec(int type, int encode, void * bytes, float * values) {
    const auto t = static_cast<ggml_type>(type);
    const int d = 2560;
    if (t == GGML_TYPE_F32) {
        if (encode) std::memcpy(bytes, values, sizeof(float)*d);
        else std::memcpy(values, bytes, sizeof(float)*d);
        return 0;
    }
    if (encode) {
        if (ggml_quantize_requires_imatrix(t)) return -1;
        auto n = ggml_quantize_chunk(t, values, bytes, 0, 1, d, nullptr);
        if (n != ggml_row_size(t, d)) return -2;
    }
    auto traits = ggml_get_type_traits(t);
    if (!traits || !traits->to_float) return -3;
    traits->to_float(bytes, values, d);
    return 0;
}
