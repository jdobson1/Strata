// fitq2_canonical.hpp - q4_lite (Qwen4-35B-A3B) canonical tensor view over a FITQ v2 archive.
//
// The engine speaks `blk.<N>.<suffix>` names with canonical [N, K] orientation
// (engine/src/core/layout.cpp check_one).  This header resolves a canonical
// name to its FITQ manifest entry, decodes it (packed / plain8 / exact) and
// returns it in the canonical layout (transposes / conv1d reshape applied).
#pragma once

#include "fitq2_loader.hpp"
#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::q4lite::fitq2 {

using ::ink::fitq2::Fitq2CodeDesc;
using ::ink::fitq2::Fitq2Kind;
using ::ink::fitq2::Fitq2ModelArchive;
using ::ink::fitq2::Fitq2TensorRecord;
using ::ink::fitq2::FITQ2_CODE_TABLE;
using ::ink::fitq2::code_idx_from_id;
using ::ink::fitq2::f16_to_f32;
using ::ink::fitq2::lookup_by_id;
using ::ink::fitq2::packed_stream_bytes;
using ::ink::fitq2::reconstruct_unrotated_f32;

// llama.cpp HF->GGUF conversion transforms (conversion/qwen.py: Qwen3NextModel +
// _LinearAttentionVReorderBase, + conversion/qwen4exp.py), driven by the model's GDN dims
// (GdnDims below, read from config.json).
enum Xform {
    XF_NONE = 0,
    XF_ADD1,      // norm.weight: GGUF stores (w + 1) for every norm except linear_attn.norm.weight
    XF_SSMA,      // A_log -> -exp(A_log), then V-heads reorder (n_v_heads, head_dim 1)
    XF_G32,       // n_v_heads V-head reorder (in_proj_a/b rows, dt_bias; head_dim 1)
    XF_CONV1D,    // conv1d: V channel rows [qk_rows : qk_rows + v_rows] reordered (n_v_heads x head_v_dim)
    XF_QKV_V,     // in_proj_qkv: V output rows [qk_rows : qk_rows + v_rows] reordered
    XF_GATE,      // in_proj_z: all v_rows output rows reordered
    XF_OUT_COLS,  // out_proj: input columns (v_rows) reordered
};

// GDN dims the llama.cpp conversion reorder is driven by (config.json text_config):
//   linear_num_key_heads, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim.
// Qwen4-35B-A3B: 16 key heads, 32 value heads, 128 / 128.
struct GdnDims {
    int n_k_heads = 16;
    int n_v_heads = 32;
    int head_k_dim = 128;
    int head_v_dim = 128;
    int n_v_per_k() const { return n_k_heads > 0 ? n_v_heads / n_k_heads : 0; }
    size_t qk_rows() const { return 2 * (size_t)n_k_heads * (size_t)head_k_dim; }  // q + k output rows
    size_t v_rows() const { return (size_t)n_v_heads * (size_t)head_v_dim; }
    bool valid() const {
        return n_k_heads > 0 && n_v_heads > 0 && head_k_dim > 0 && head_v_dim > 0 &&
               n_v_heads % n_k_heads == 0;
    }
};

// Read the four GDN dims from <model_dir>/config.json (text_config, or the top level).
inline bool load_gdn_dims(const std::string& model_dir, GdnDims& out, std::string& err) {
    const std::string path = model_dir + "/config.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    json::Value root;
    try {
        root = json::parse(text);
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
    const json::Value& tc = root.contains("text_config") ? root["text_config"] : root;
    auto get = [&](const char* k, int& dst) -> bool {
        if (!tc.contains(k) || !tc[k].is_number()) { err = path + ": missing " + k; return false; }
        dst = tc[k].as_int();
        return true;
    };
    GdnDims d;
    if (!get("linear_num_key_heads", d.n_k_heads)) return false;
    if (!get("linear_num_value_heads", d.n_v_heads)) return false;
    if (!get("linear_key_head_dim", d.head_k_dim)) return false;
    if (!get("linear_value_head_dim", d.head_v_dim)) return false;
    if (!d.valid()) { err = path + ": invalid GDN dims"; return false; }
    out = d;
    return true;
}

// grouped (k-major) -> tiled (v-major) V-head reorder along rows [row0, row0+nrows):
//   out[(v*K + k)*hd + d] = in[(k*VP + v)*hd + d],  nrows == K * VP * hd
inline void reorder_v_heads_rows(std::vector<float>& data, size_t row0, size_t nrows,
                                 size_t row_len, int K, int VP, int hd) {
    if (K <= 0 || VP <= 0 || hd <= 0 || (size_t)K * (size_t)VP * (size_t)hd != nrows)
        throw std::runtime_error("V-head reorder: dims do not match the tensor rows");
    if ((row0 + nrows) * row_len > data.size())
        throw std::runtime_error("V-head reorder: rows out of range");
    std::vector<float> tmp(data.begin() + (std::ptrdiff_t)(row0 * row_len),
                           data.begin() + (std::ptrdiff_t)((row0 + nrows) * row_len));
    for (int k = 0; k < K; ++k)
        for (int v = 0; v < VP; ++v)
            for (int d = 0; d < hd; ++d) {
                const size_t in_row = ((size_t)k * (size_t)VP + (size_t)v) * (size_t)hd + (size_t)d;
                const size_t out_row = ((size_t)v * (size_t)K + (size_t)k) * (size_t)hd + (size_t)d;
                std::memcpy(&data[(row0 + out_row) * row_len], &tmp[in_row * row_len],
                            row_len * sizeof(float));
            }
}

// same reorder along the columns of each row (row_len == K * VP * hd)
inline void reorder_v_heads_cols(std::vector<float>& data, size_t nrows, size_t row_len,
                                 int K, int VP, int hd) {
    if (K <= 0 || VP <= 0 || hd <= 0 || (size_t)K * (size_t)VP * (size_t)hd != row_len)
        throw std::runtime_error("V-head reorder: dims do not match the tensor columns");
    std::vector<float> tmp(row_len);
    for (size_t r = 0; r < nrows && (r + 1) * row_len <= data.size(); ++r) {
        float* row = data.data() + r * row_len;
        std::memcpy(tmp.data(), row, row_len * sizeof(float));
        for (int k = 0; k < K; ++k)
            for (int v = 0; v < VP; ++v)
                for (int d = 0; d < hd; ++d) {
                    const size_t in_col = ((size_t)k * (size_t)VP + (size_t)v) * (size_t)hd + (size_t)d;
                    const size_t out_col = ((size_t)v * (size_t)K + (size_t)k) * (size_t)hd + (size_t)d;
                    row[out_col] = tmp[in_col];
                }
    }
}

// How a canonical tensor maps onto its FITQ2 source record.
struct CanonicalSource {
    std::string fitq_name;     // manifest key of the source tensor
    bool transpose = false;    // FITQ [K, N]  -> canonical [N, K]
    int  conv1d_channels = 0;  // >0: FITQ [C, 1, D] -> canonical [D, C] (ssm_conv1d.weight)
    int  row_offset = -1;      // >=0: take rows [row_offset, row_offset + row_count) of a fused record
    int  row_count = 0;        //      (indexer.index_qk_proj: q = 512 rows, k = 128 rows) before transposing
    int  xform = XF_NONE;      // llama.cpp HF->GGUF conversion transform (see enum Xform)
};

// Resolve "blk.<N>.<suffix>" / "output.weight" / "token_embd.weight".
inline bool canonical_source(const std::string& canonical, CanonicalSource& out) {
    out = CanonicalSource{};
    struct Entry { const char* canon; const char* fitq; bool tr; int conv; int roff; int rcnt; int xf; };
    // Non-layer tensors (the model-level hyper-connection mixer + lm_head + PLE block).
    static const Entry kTop[] = {
        {nullptr, nullptr, false, 0, -1, 0}
    };
    (void)kTop;
    if (canonical == "output.weight") {
        out.fitq_name = "lm_head.weight";
        return true;
    }
    if (canonical == "token_embd.weight") {
        out.fitq_name = "model.language_model.embed_tokens.weight";
        return true;
    }
    if (canonical == "output_hc_down.weight") {
        out.fitq_name = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight";
        out.transpose = true;
        return true;
    }
    if (canonical == "output_hc_up.weight") {
        out.fitq_name = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight";
        out.transpose = true;
        return true;
    }
    if (canonical == "output_hc_norm.weight") {
        out.fitq_name = "model.language_model.hyper_connection_mixer.hc_norm.weight";
        out.xform = XF_ADD1;
        return true;
    }
    if (canonical.rfind("blk.", 0) != 0) return false;
    const size_t dot = canonical.find('.', 4);
    if (dot == std::string::npos) return false;
    const std::string layer = canonical.substr(4, dot - 4);
    for (char c : layer) if (c < '0' || c > '9') return false;
    const std::string suffix = canonical.substr(dot + 1);
    const std::string p = "model.language_model.layers." + layer + ".";
    static const Entry kMap[] = {
        // GDN (linear attention) layers
        {"attn_qkv.weight",     "linear_attn.in_proj_qkv.weight",  true,  0, -1, 0, XF_QKV_V},
        {"attn_gate.weight",    "linear_attn.in_proj_z.weight",    true,  0, -1, 0, XF_GATE},
        {"ssm_out.weight",      "linear_attn.out_proj.weight",     true,  0, -1, 0, XF_OUT_COLS},
        {"ssm_conv1d.weight",   "linear_attn.conv1d.weight",       false, 8192, -1, 0, XF_CONV1D},
        {"ssm_a",               "linear_attn.A_log",               false, 0, -1, 0, XF_SSMA},
        {"ssm_dt.bias",         "linear_attn.dt_bias",             false, 0, -1, 0, XF_G32},
        {"ssm_alpha.weight",    "linear_attn.in_proj_a.weight",    true,  0, -1, 0, XF_G32},
        {"ssm_beta.weight",     "linear_attn.in_proj_b.weight",    true,  0, -1, 0, XF_G32},
        {"ssm_norm.weight",     "linear_attn.norm.weight",         false, 0, -1, 0, XF_NONE},
        // QSA (full attention + indexer) layers; the indexer q/k projection is fused (q 512 + k 128 rows)
        {"attn_q.weight",       "self_attn.q_proj.weight",         true,  0, -1, 0, XF_NONE},
        {"attn_k.weight",       "self_attn.k_proj.weight",         true,  0, -1, 0, XF_NONE},
        {"attn_v.weight",       "self_attn.v_proj.weight",         true,  0, -1, 0, XF_NONE},
        {"attn_output.weight",  "self_attn.o_proj.weight",         true,  0, -1, 0, XF_NONE},
        {"attn_q_norm.weight",  "self_attn.q_norm.weight",         false, 0, -1, 0, XF_ADD1},
        {"attn_k_norm.weight",  "self_attn.k_norm.weight",         false, 0, -1, 0, XF_ADD1},
        {"indexer.q_proj.weight", "self_attn.indexer.index_qk_proj.weight", true, 0, 0, 512, XF_NONE},
        {"indexer.k_proj.weight", "self_attn.indexer.index_qk_proj.weight", true, 0, 512, 128, XF_NONE},
        {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", false, 0, -1, 0, XF_ADD1},
        {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", false, 0, -1, 0, XF_ADD1},
        // shared (all layers)
        {"ffn_gate_inp.weight", "mlp.gate.weight",                 true,  0, -1, 0, XF_NONE},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", true, 0, -1, 0, XF_NONE},
        {"ffn_up_shexp.weight",   "mlp.shared_expert.up_proj.weight",   true, 0, -1, 0, XF_NONE},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", true, 0, -1, 0, XF_NONE},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight",  false, 0, -1, 0, XF_NONE},
        {"hc_attn_norm.weight",  "attn_hyper_connection.hc_norm.weight",             false, 0, -1, 0, XF_ADD1},
        {"hc_attn_down.weight",  "attn_hyper_connection.input_mix_weight_down.weight", true, 0, -1, 0, XF_NONE},
        {"hc_attn_up.weight",    "attn_hyper_connection.input_mix_weight_up.weight",   true, 0, -1, 0, XF_NONE},
        {"hc_attn_inject.weight","attn_hyper_connection.block_inject_weight.weight",   true, 0, -1, 0, XF_NONE},
        {"hc_ffn_norm.weight",   "mlp_hyper_connection.hc_norm.weight",             false, 0, -1, 0, XF_ADD1},
        {"hc_ffn_down.weight",   "mlp_hyper_connection.input_mix_weight_down.weight", true, 0, -1, 0, XF_NONE},
        {"hc_ffn_up.weight",     "mlp_hyper_connection.input_mix_weight_up.weight",   true, 0, -1, 0, XF_NONE},
        {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight",   true, 0, -1, 0, XF_NONE},
        // PLE block (lives on layer 1 in the canonical layout)
        {"ple_key.weight",       "ple.key_proj.weight",            true,  0, -1, 0, XF_NONE},
        {"ple_value.weight",     "ple.value_proj.weight",          true,  0, -1, 0, XF_NONE},
        {"ple_conv1d.weight",    "ple.conv1d.weight",              false, 8192, -1, 0, XF_NONE},
        {"ple_norm_conv.weight","ple.norm_conv.weight",            false, 0, -1, 0, XF_ADD1},
        {"ple_norm_key.weight", "ple.norm_key.weight",             false, 0, -1, 0, XF_ADD1},
        {"ple_norm_query.weight","ple.norm_query.weight",          false, 0, -1, 0, XF_ADD1},
    };
    for (const Entry& e : kMap) {
        if (suffix == e.canon) {
            out.fitq_name = p + e.fitq;
            out.transpose = e.tr;
            out.conv1d_channels = e.conv;
            out.row_offset = e.roff;
            out.row_count = e.rcnt;
            out.xform = e.xf;
            return true;
        }
    }
    return false;
}

namespace detail {

inline std::vector<float> s_row_f32(const Fitq2ModelArchive& ar, const std::string& name, size_t n) {
    const std::string dt = ar.part_dtype(name, "s_row");
    const size_t nbytes = ar.part_nbytes(name, "s_row");
    std::vector<uint8_t> raw(nbytes);
    if (nbytes) ar.read_part(name, "s_row", raw.data(), nbytes);
    std::vector<float> out(n);
    auto u16 = [&](size_t i) { uint16_t v; std::memcpy(&v, raw.data() + i * 2, 2); return v; };
    if (dt == "F32") {
        std::memcpy(out.data(), raw.data(), std::min(nbytes, n * sizeof(float)));
    } else if (dt == "F16") {
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(u16(i));
    } else if (dt == "BF16") {
        for (size_t i = 0; i < n; ++i) { uint32_t f = (uint32_t)u16(i) << 16; std::memcpy(&out[i], &f, 4); }
    } else {
        throw std::runtime_error("fitq2: unsupported s_row dtype " + dt);
    }
    return out;
}

// Decode a code-carrying record (packed streams or plain8) to FITQ-order F32 [rows, cols].
inline std::vector<float> decode_coded(const Fitq2ModelArchive& ar, const std::string& name,
                                       const Fitq2TensorRecord& rec) {
    const bool plain = (rec.kind == Fitq2Kind::Plain8);
    const Fitq2CodeDesc* spec = nullptr;
    if (plain) {
        spec = lookup_by_id(8);
        if (!spec) throw std::runtime_error("fitq2: no plain8 code descriptor");
    } else {
        spec = &FITQ2_CODE_TABLE[code_idx_from_id(rec.code_id)];
    }
    const size_t rows = (size_t)rec.shape[0], cols = (size_t)rec.shape[1];
    std::vector<uint8_t> src;
    if (plain) {
        const size_t n = rows * cols;
        src.resize(n);
        ar.read_part(name, "u8", src.data(), n);
    } else {
        const size_t st_bytes = packed_stream_bytes(*spec, rows, cols);
        const size_t have = ar.part_nbytes(name, "streams");
        if (have != st_bytes) throw std::runtime_error("fitq2: streams size mismatch for " + name);
        src.resize(st_bytes);
        ar.read_part(name, "streams", src.data(), st_bytes);
    }
    std::vector<float> scales = s_row_f32(ar, name, rows);
    std::vector<uint32_t> sins;
    if (rec.has_sign_in) {
        const size_t nw = (cols + 31u) / 32u;
        sins.resize(nw);
        ar.read_part(rec.sign_in, "bits", sins.data(), nw * sizeof(uint32_t));
    }
    std::vector<uint32_t> outs;
    const uint32_t* out_ptr = nullptr;
    size_t out_words = 0;
    if (rec.parts.count("out_signs")) {
        const size_t nw = (rows + 31u) / 32u;
        outs.resize(nw);
        ar.read_part(name, "out_signs", outs.data(), nw * sizeof(uint32_t));
        out_ptr = outs.data();
        out_words = nw;
    }
    const float unit = plain ? 0.0f : (rec.has_unit ? rec.unit : spec->unit_f32());
    std::vector<float> out(rows * cols);
    reconstruct_unrotated_f32(*spec, src.data(), src.size(), scales.data(), rows, rows, cols,
                              rec.rot_in, sins.empty() ? nullptr : sins.data(), sins.size(),
                              rec.rot_out, out_ptr, out_words, out.data(), out.size(), unit);
    return out;
}

}  // namespace detail

// Decode a canonical q4_lite tensor to F32 in the canonical layout/shape.
// Returns false with `err` set when the name is unknown or the record cannot be decoded.
inline bool decode_canonical_f32(const Fitq2ModelArchive& ar, const std::string& canonical,
                                 std::vector<float>& out, std::vector<int64_t>& canon_shape,
                                 std::string& err, const GdnDims& gdn = GdnDims{}) {
    CanonicalSource cs;
    if (!canonical_source(canonical, cs)) { err = "no FITQ2 mapping for " + canonical; return false; }
    if (!ar.has(cs.fitq_name)) { err = "FITQ2 archive lacks " + cs.fitq_name; return false; }
    try {
        const Fitq2TensorRecord& rec = ar.require(cs.fitq_name);
        std::vector<float> src;
        if (rec.kind == Fitq2Kind::Packed || rec.kind == Fitq2Kind::Plain8) {
            src = detail::decode_coded(ar, cs.fitq_name, rec);
        } else if (rec.kind == Fitq2Kind::Exact) {
            const std::string dt = ar.part_dtype(cs.fitq_name, "data");
            const size_t nbytes = ar.part_nbytes(cs.fitq_name, "data");
            std::vector<uint8_t> raw(nbytes);
            ar.read_part(cs.fitq_name, "data", raw.data(), nbytes);
            if (dt == "BF16") {
                const size_t n = nbytes / 2;
                src.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    uint16_t h; std::memcpy(&h, raw.data() + i * 2, 2);
                    uint32_t f = (uint32_t)h << 16;
                    std::memcpy(&src[i], &f, 4);
                }
            } else if (dt == "F16") {
                const size_t n = nbytes / 2;
                src.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    uint16_t h; std::memcpy(&h, raw.data() + i * 2, 2);
                    src[i] = f16_to_f32(h);
                }
            } else if (dt == "F32") {
                src.resize(nbytes / 4);
                std::memcpy(src.data(), raw.data(), nbytes);
            } else {
                err = "unsupported exact dtype " + dt + " for " + cs.fitq_name;
                return false;
            }
        } else if (rec.kind == Fitq2Kind::Int8Row) {
            // embed_tokens.weight: per-row f16 scale + 2048 signed bytes (value = scale * (q - 128))
            std::vector<uint16_t> bf;
            ar.dequant_int8row_all_to_bf16(cs.fitq_name, bf);
            src.resize(bf.size());
            for (size_t i = 0; i < bf.size(); ++i) {
                uint32_t f = (uint32_t) bf[i] << 16;
                std::memcpy(&src[i], &f, 4);
            }
        } else {
            err = "unsupported FITQ2 kind for " + cs.fitq_name;
            return false;
        }
        // FITQ stores a matrix [N, K] row-major (fitq_linear_f32: shape[0] = N output rows,
        // shape[1] = K input columns, row-major).  The engine's WeightRef is ggml order: ne0 = K
        // (contiguous), ne1 = N — the SAME memory, so NO data moves; only the engine dims are
        // (K, N).  (layout.cpp: attn_qkv ne0 = n_embd, ne1 = ssm_conv_channels.)  The `transpose`
        // flag now only documents that the matrix is the [N, K] shape; data must not be transposed.
        // 1-D records keep it flat; a [1, K] record is the 1-D vector of K elements
        // (ffn_gate_inp_shexp.weight: 2048 elements, ne0 = 2048, ne1 = 0).
        (void) cs.transpose;
        // llama.cpp conversion transforms (see enum Xform)
        switch (cs.xform) {
            case XF_ADD1:
                for (float& v : src) v += 1.0f;
                break;
            case XF_SSMA: {
                for (float& v : src) v = -std::exp(v);
                const size_t row_len = rec.shape.size() >= 2 ? (size_t)rec.shape[1] : 1u;
                reorder_v_heads_rows(src, 0, (size_t)gdn.n_v_heads, row_len, gdn.n_k_heads,
                                     gdn.n_v_per_k(), 1);
                break;
            }
            case XF_G32: {
                const size_t row_len = rec.shape.size() >= 2 ? (size_t)rec.shape[1] : 1u;
                reorder_v_heads_rows(src, 0, (size_t)gdn.n_v_heads, row_len, gdn.n_k_heads,
                                     gdn.n_v_per_k(), 1);
                break;
            }
            case XF_CONV1D:
                reorder_v_heads_rows(src, gdn.qk_rows(), gdn.v_rows(), (size_t)rec.shape[2],
                                     gdn.n_k_heads, gdn.n_v_per_k(), gdn.head_v_dim);
                break;
            case XF_QKV_V:
                reorder_v_heads_rows(src, gdn.qk_rows(), gdn.v_rows(), (size_t)rec.shape[1],
                                     gdn.n_k_heads, gdn.n_v_per_k(), gdn.head_v_dim);
                break;
            case XF_GATE:
                reorder_v_heads_rows(src, 0, gdn.v_rows(), (size_t)rec.shape[1], gdn.n_k_heads,
                                     gdn.n_v_per_k(), gdn.head_v_dim);
                break;
            case XF_OUT_COLS:
                reorder_v_heads_cols(src, (size_t)rec.shape[0], (size_t)rec.shape[1], gdn.n_k_heads,
                                     gdn.n_v_per_k(), gdn.head_v_dim);
                break;
            default: break;
        }
        if (rec.shape.size() < 2) {
            canon_shape = { (int64_t)src.size() };
            out = std::move(src);
            return true;
        }
        const size_t r = (size_t)rec.shape[0], c = (size_t)rec.shape[1];
        // Fused records: take a row block (indexer.index_qk_proj: q rows 0..512, k rows 512..640).
        const float* sp = src.data();
        size_t rr = r;
        std::vector<float> sliced;
        if (cs.row_offset >= 0) {
            if ((size_t)(cs.row_offset + cs.row_count) > r) {
                err = "row slice out of range for " + canonical;
                return false;
            }
            sliced.assign(src.begin() + (size_t)cs.row_offset * c,
                          src.begin() + (size_t)(cs.row_offset + cs.row_count) * c);
            sp = sliced.data();
            rr = (size_t)cs.row_count;
        }
        if (rec.shape.size() == 3 && cs.conv1d_channels > 0) {
            // nn.Conv1d depthwise weight [D, 1, K] -> engine ne0 = K, ne1 = D (memory unchanged)
            const size_t D = (size_t)rec.shape[0], Kk = (size_t)rec.shape[2];
            if (D * Kk != src.size()) { err = "conv1d shape mismatch for " + canonical; return false; }
            canon_shape = { (int64_t)Kk, (int64_t)D };
            out = std::move(src);
            return true;
        }
        if (rr == 1) {
            canon_shape = { (int64_t)c };
            if (cs.row_offset >= 0) out = std::move(sliced); else out = std::move(src);
            return true;
        }
        canon_shape = { (int64_t)c, (int64_t)rr };
        if (cs.row_offset >= 0) out = std::move(sliced); else out = std::move(src);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Same, as BF16 words (the pack's dense.bin storage: 2 bytes/element).
inline bool decode_canonical_bf16(const Fitq2ModelArchive& ar, const std::string& canonical,
                                  std::vector<uint16_t>& out, std::vector<int64_t>& canon_shape,
                                  std::string& err, const GdnDims& gdn = GdnDims{}) {
    std::vector<float> f;
    if (!decode_canonical_f32(ar, canonical, f, canon_shape, err, gdn)) return false;
    out.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        uint32_t u; std::memcpy(&u, &f[i], 4);
        out[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
    }
    return true;
}

}  // namespace strata::q4lite::fitq2
