// fitq2_canonical.hpp - q4_lite (Qwen4-35B-A3B) canonical tensor view over a FITQ v2 archive.
//
// The engine speaks `blk.<N>.<suffix>` names with canonical [N, K] orientation
// (engine/src/core/layout.cpp check_one).  This header resolves a canonical
// name to its FITQ manifest entry, decodes it (packed / plain8 / exact) and
// returns it in the canonical layout (transposes / conv1d reshape applied).
#pragma once

#include "fitq2_loader.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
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

// How a canonical tensor maps onto its FITQ2 source record.
struct CanonicalSource {
    std::string fitq_name;     // manifest key of the source tensor
    bool transpose = false;    // FITQ [K, N]  -> canonical [N, K]
    int  conv1d_channels = 0;  // >0: FITQ [C, 1, D] -> canonical [D, C] (ssm_conv1d.weight)
};

// Resolve "blk.<N>.<suffix>" / "output.weight" / "token_embd.weight".
inline bool canonical_source(const std::string& canonical, CanonicalSource& out) {
    out = CanonicalSource{};
    if (canonical == "output.weight") {
        out.fitq_name = "lm_head.weight";
        return true;
    }
    if (canonical == "token_embd.weight") {
        out.fitq_name = "model.language_model.embed_tokens.weight";
        return true;
    }
    if (canonical.rfind("blk.", 0) != 0) return false;
    const size_t dot = canonical.find('.', 4);
    if (dot == std::string::npos) return false;
    const std::string layer = canonical.substr(4, dot - 4);
    for (char c : layer) if (c < '0' || c > '9') return false;
    const std::string suffix = canonical.substr(dot + 1);
    const std::string p = "model.language_model.layers." + layer + ".";
    struct Entry { const char* canon; const char* fitq; bool tr; int conv; };
    static const Entry kMap[] = {
        {"attn_qkv.weight",     "linear_attn.in_proj_qkv.weight",  true,  0},
        {"attn_gate.weight",    "linear_attn.in_proj_z.weight",    true,  0},
        {"ssm_out.weight",      "linear_attn.out_proj.weight",     true,  0},
        {"ssm_conv1d.weight",   "linear_attn.conv1d.weight",       false, 8192},
        {"ssm_a",               "linear_attn.A_log",               false, 0},
        {"ssm_dt.bias",         "linear_attn.dt_bias",             false, 0},
        {"ssm_alpha.weight",    "linear_attn.in_proj_a.weight",    true,  0},
        {"ssm_beta.weight",     "linear_attn.in_proj_b.weight",    true,  0},
        {"ssm_norm.weight",     "linear_attn.norm.weight",         false, 0},
        {"ffn_gate_inp.weight", "mlp.gate.weight",                 true,  0},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", true, 0},
        {"ffn_up_shexp.weight",   "mlp.shared_expert.up_proj.weight",   true, 0},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", true, 0},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight",  false, 0},
        {"hc_attn_norm.weight",  "attn_hyper_connection.hc_norm.weight",            false, 0},
        {"hc_attn_down.weight",  "attn_hyper_connection.input_mix_weight_down.weight", true, 0},
        {"hc_attn_up.weight",    "attn_hyper_connection.input_mix_weight_up.weight",   true, 0},
        {"hc_attn_inject.weight","attn_hyper_connection.block_inject_weight.weight",   true, 0},
        {"hc_ffn_norm.weight",   "mlp_hyper_connection.hc_norm.weight",             false, 0},
        {"hc_ffn_down.weight",   "mlp_hyper_connection.input_mix_weight_down.weight", true, 0},
        {"hc_ffn_up.weight",     "mlp_hyper_connection.input_mix_weight_up.weight",   true, 0},
        {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight",   true, 0},
    };
    for (const Entry& e : kMap) {
        if (suffix == e.canon) {
            out.fitq_name = p + e.fitq;
            out.transpose = e.tr;
            out.conv1d_channels = e.conv;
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
                                 std::string& err) {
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
        } else {
            err = "unsupported FITQ2 kind for " + cs.fitq_name;
            return false;
        }
        // FITQ layout: shape[0] rows x shape[1] cols (row-major). 1-D records keep it flat.
        if (rec.shape.size() < 2) {
            canon_shape = { (int64_t)src.size() };
            out = std::move(src);
            return true;
        }
        const size_t r = (size_t)rec.shape[0], c = (size_t)rec.shape[1];
        if (cs.conv1d_channels > 0 && rec.shape.size() == 3) {
            // [C, 1, D] -> canonical [D, C]
            const size_t C = (size_t)rec.shape[0], D = (size_t)rec.shape[2];
            if (C * D != src.size()) { err = "conv1d shape mismatch for " + canonical; return false; }
            out.assign(C * D, 0.f);
            for (size_t cc = 0; cc < C; ++cc)
                for (size_t d = 0; d < D; ++d)
                    out[d * C + cc] = src[cc * D + d];
            canon_shape = { (int64_t)D, (int64_t)C };
            return true;
        }
        if (cs.transpose) {
            // FITQ [rows, cols] -> canonical [cols, rows]
            out.assign(r * c, 0.f);
            for (size_t i = 0; i < r; ++i)
                for (size_t j = 0; j < c; ++j)
                    out[j * r + i] = src[i * c + j];
            canon_shape = { (int64_t)c, (int64_t)r };
            return true;
        }
        canon_shape = { (int64_t)r, (int64_t)c };
        out = std::move(src);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Same, as BF16 words (the pack's dense.bin storage: 2 bytes/element).
inline bool decode_canonical_bf16(const Fitq2ModelArchive& ar, const std::string& canonical,
                                  std::vector<uint16_t>& out, std::vector<int64_t>& canon_shape,
                                  std::string& err) {
    std::vector<float> f;
    if (!decode_canonical_f32(ar, canonical, f, canon_shape, err)) return false;
    out.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        uint32_t u; std::memcpy(&u, &f[i], 4);
        out[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
    }
    return true;
}

}  // namespace strata::q4lite::fitq2
