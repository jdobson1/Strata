// fitq2_pack.cpp - build the q4_lite (Qwen4-35B-A3B) dense pack from a FITQ v2 archive.
//
//   fitq2_pack <fitq_model_dir> <out_pack_dir>
//
// Writes <out>/dense.bin + <out>/index.txt (strata pack index v3) for every non-expert
// tensor the q4_lite engine reads from the pack (GDN layers 0..39 except the QSA layers
// 3,7,11,...39; PLE block on layer 1; lm_head; output hyper-connection mixer).  The
// experts (mlp.experts.N.*) and the PLE ngram table (ple_embedding.*) are NOT written
// here.  Storage kind follows the engine's FORM table: F32 (kind 2) for norms/ssm
// scalars, F16 (kind 5) for ple_conv1d, BF16 (kind 4) for everything else.
#include "fitq2_canonical.hpp"

#include <sys/stat.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::q4lite::fitq2;

static const int kAlign = 64;
static const int kLayers = 40;

static std::string suffix_of(const std::string& canonical) {
    if (canonical.rfind("blk.", 0) != 0) return canonical;
    const size_t dot = canonical.find('.', 4);
    return dot == std::string::npos ? canonical : canonical.substr(dot + 1);
}

// Engine FORM table (engine/src/core/layout.cpp): F32 / F16 / else BF16.
static const char* form_of(const std::string& canonical) {
    const std::string s = suffix_of(canonical);
    static const char* kF32[] = {
        "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight",
        "attn_q_norm.weight", "attn_k_norm.weight",
        "indexer.q_norm.weight", "indexer.k_norm.weight",
        "hc_attn_norm.weight", "hc_ffn_norm.weight", "output_hc_norm.weight",
        "ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight",
    };
    for (const char* n : kF32) if (s == n) return "F32";
    if (s == "ple_conv1d.weight") return "F16";
    return "BF16";
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;               // underflow to zero
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);  // overflow/inf
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

struct Row {
    std::string name;
    int kind = 4;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: fitq2_pack <fitq_model_dir> <out_pack_dir>\n");
        return 2;
    }
    const std::string model_dir = argv[1], out_dir = argv[2];
    ::mkdir(out_dir.c_str(), 0755);

    Fitq2ModelArchive ar;
    ar.open(model_dir, false, false);

    GdnDims gdn_dims;
    std::string gerr;
    if (!load_gdn_dims(model_dir, gdn_dims, gerr)) {
        std::fprintf(stderr, "fitq2_pack: %s\n", gerr.c_str());
        return 1;
    }
    std::printf("GDN dims: n_k_heads=%d n_v_heads=%d n_v_per_k=%d head_k_dim=%d head_v_dim=%d\n",
                gdn_dims.n_k_heads, gdn_dims.n_v_heads, gdn_dims.n_v_per_k(), gdn_dims.head_k_dim,
                gdn_dims.head_v_dim);

    // ---- canonical tensor list -------------------------------------------------
    std::vector<std::string> names;
    const char* gdn[] = {"attn_gate.weight", "attn_qkv.weight", "ssm_a", "ssm_alpha.weight",
                         "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight",
                         "ssm_out.weight"};
    const char* qsa[] = {"attn_k.weight", "attn_k_norm.weight", "attn_output.weight", "attn_q.weight",
                         "attn_q_norm.weight", "attn_v.weight", "indexer.k_norm.weight",
                         "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.q_proj.weight"};
    const char* shared[] = {"ffn_down_shexp.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                            "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                            "hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_norm.weight",
                            "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight",
                            "hc_ffn_norm.weight", "hc_ffn_up.weight"};
    const char* ple[] = {"ple_conv1d.weight", "ple_key.weight", "ple_norm_conv.weight",
                         "ple_norm_key.weight", "ple_norm_query.weight", "ple_value.weight"};
    int n_qsa = 0, n_gdn = 0;
    for (int L = 0; L < kLayers; ++L) {
        const std::string pfx = "blk." + std::to_string(L) + ".";
        const std::string lp = "model.language_model.layers." + std::to_string(L) + ".";
        const bool is_qsa = ar.has(lp + "self_attn.q_proj.weight");
        if (is_qsa) {
            ++n_qsa;
            for (const char* s : qsa) names.push_back(pfx + s);
        } else {
            ++n_gdn;
            for (const char* s : gdn) names.push_back(pfx + s);
        }
        for (const char* s : shared) names.push_back(pfx + s);
        if (L == 1) for (const char* s : ple) names.push_back(pfx + s);
    }
    for (const char* s : {"output.weight", "output_hc_down.weight", "output_hc_norm.weight",
                          "output_hc_up.weight", "token_embd.weight"})
        names.push_back(s);
    std::sort(names.begin(), names.end());
    std::printf("canonical dense tensors: %zu (layers: %d GDN, %d QSA)\n", names.size(), n_gdn, n_qsa);

    // ---- write dense.bin + index rows -------------------------------------------
    const std::string bin_path = out_dir + "/dense.bin";
    const std::string bin_tmp = bin_path + ".tmp";
    FILE* fo = std::fopen(bin_tmp.c_str(), "wb");
    if (!fo) { std::fprintf(stderr, "fitq2_pack: cannot open %s\n", bin_tmp.c_str()); return 1; }

    std::vector<Row> rows;
    rows.reserve(names.size());
    uint64_t at = 0, total = 0;
    int nfail = 0;
    for (const std::string& name : names) {
        std::vector<float> f;
        std::vector<int64_t> shape;
        std::string err;
        if (!decode_canonical_f32(ar, name, f, shape, err, gdn_dims)) {
            std::fprintf(stderr, "fitq2_pack: %s: %s\n", name.c_str(), err.c_str());
            ++nfail;
            continue;
        }
        const char* form = form_of(name);
        const int kind = std::strcmp(form, "F32") == 0 ? 2 : (std::strcmp(form, "F16") == 0 ? 5 : 4);
        std::vector<uint8_t> buf;
        if (kind == 2) {
            buf.resize(f.size() * 4);
            std::memcpy(buf.data(), f.data(), buf.size());
        } else if (kind == 5) {
            buf.resize(f.size() * 2);
            for (size_t i = 0; i < f.size(); ++i) {
                uint16_t h = f32_to_f16(f[i]);
                std::memcpy(buf.data() + i * 2, &h, 2);
            }
        } else {
            buf.resize(f.size() * 2);
            for (size_t i = 0; i < f.size(); ++i) {
                uint16_t h = f32_to_bf16(f[i]);
                std::memcpy(buf.data() + i * 2, &h, 2);
            }
        }
        Row r;
        r.name = name;
        r.kind = kind;
        r.offset = at;
        r.bytes = buf.size();
        r.ne0 = shape.size() > 0 ? shape[0] : 0;
        r.ne1 = shape.size() > 1 ? shape[1] : 0;
        std::fwrite(buf.data(), 1, buf.size(), fo);
        const size_t pad = (kAlign - (buf.size() % kAlign)) % kAlign;
        if (pad) { static const uint8_t z[64] = {0}; std::fwrite(z, 1, pad, fo); }
        at += buf.size() + pad;
        total += buf.size();
        rows.push_back(std::move(r));
        std::printf("[%3zu/%zu] %-34s %s ne0=%lld ne1=%lld %.1f MB\n", rows.size(), names.size(),
                    name.c_str(), form, (long long)rows.back().ne0, (long long)rows.back().ne1,
                    buf.size() / 1e6);
        std::fflush(stdout);
    }
    std::fclose(fo);
    if (nfail) {
        std::fprintf(stderr, "fitq2_pack: %d tensors failed\n", nfail);
        return 1;
    }

    // ---- index.txt (v3, 19 columns) ---------------------------------------------
    const std::string idx_tmp = out_dir + "/index.txt.tmp";
    FILE* fi = std::fopen(idx_tmp.c_str(), "w");
    if (!fi) { std::fprintf(stderr, "fitq2_pack: cannot open %s\n", idx_tmp.c_str()); return 1; }
    std::fprintf(fi, "# strata pack index v3 -- generated by fitq2_pack from a FITQ v2 archive\n");
    std::fprintf(fi, "# align %d pool %llu tensors %zu\n", kAlign, (unsigned long long)at, rows.size());
    for (const Row& r : rows) {
        std::fprintf(fi, "%s 0 %d %llu %llu %llu %llu %lld %lld 0 0 1 0 0 0 0 0 0 0\n", r.name.c_str(),
                     r.kind, (unsigned long long)r.offset, (unsigned long long)r.bytes,
                     (unsigned long long)r.offset, (unsigned long long)r.bytes,
                     (long long)r.ne0, (long long)r.ne1);
    }
    std::fclose(fi);
    if (std::rename(bin_tmp.c_str(), bin_path.c_str()) != 0 ||
        std::rename(idx_tmp.c_str(), (out_dir + "/index.txt").c_str()) != 0) {
        std::fprintf(stderr, "fitq2_pack: rename failed\n");
        return 1;
    }
    std::printf("dense.bin: %llu bytes (%.2f GiB), %zu tensors\n", (unsigned long long)at,
                at / 1073741824.0, rows.size());
    return 0;
}
