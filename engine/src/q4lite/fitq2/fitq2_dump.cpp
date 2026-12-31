// fitq2_dump - host-side FITQ v2 archive probe for the fork's q4_lite engine.
//
// Reads a FITQ2 model directory (fitq_manifest.json + *.safetensors) and
// either prints a manifest summary or decodes one packed tensor to
// unrotated F32 / BF16 (the same reconstruction warpgrid does on the host).
//
// Usage:
//   fitq2_dump <model_dir>                          manifest summary
//   fitq2_dump <model_dir> --tensor <name> [--out <file>] [--bf16] [--stats]
//
// The FITQ v2 format implementation (fitq2_format.hpp / fitq2_loader.hpp and
// the models/qwen4 mapping) is vendored verbatim from the warpgrid reference
// (an unmodified copy: namespaces stay ink::fitq2).
#include "fitq2_loader.hpp"
#include "fitq2_canonical.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace ink::fitq2;

static void manifest_summary(const Fitq2ModelArchive& ar) {
    const auto& t = ar.manifest().tensors;
    std::printf("manifest tensors: %zu\n", t.size());
    std::map<std::string, size_t> kinds, codes;
    for (const auto& kv : t) {
        kinds[kv.second.kind == Fitq2Kind::Packed ? "packed" : "signs"]++;
        if (kv.second.kind == Fitq2Kind::Packed) codes[kv.second.code]++;
    }
    for (const auto& kv : kinds) std::printf("  kind %-8s %zu\n", kv.first.c_str(), kv.second);
    for (const auto& kv : codes) std::printf("  code %-10s %zu\n", kv.first.c_str(), kv.second);
}

static std::vector<float> srow_f32(const Fitq2ModelArchive& ar, const char* name, size_t N) {
    const std::string dt = ar.part_dtype(name, "s_row");
    const size_t nbytes = ar.part_nbytes(name, "s_row");
    std::vector<uint8_t> raw(nbytes);
    if (nbytes) ar.read_part(name, "s_row", raw.data(), nbytes);
    std::vector<float> out(N);
    auto u16 = [&](size_t i) { uint16_t v; std::memcpy(&v, raw.data() + i * 2, 2); return v; };
    if (dt == "F32") {
        std::memcpy(out.data(), raw.data(), std::min(nbytes, N * sizeof(float)));
    } else if (dt == "F16") {
        for (size_t i = 0; i < N; ++i) out[i] = f16_to_f32(u16(i));
    } else if (dt == "BF16") {
        for (size_t i = 0; i < N; ++i) { uint32_t f = (uint32_t)u16(i) << 16; std::memcpy(&out[i], &f, 4); }
    } else {
        std::fprintf(stderr, "fitq2_dump: unsupported s_row dtype %s for %s\n", dt.c_str(), name);
        std::exit(1);
    }
    return out;
}

static bool decode_tensor(const Fitq2ModelArchive& ar, const char* name,
                          std::vector<float>& out, bool quiet) {
    if (!ar.has(name)) {
        std::fprintf(stderr, "fitq2_dump: no such tensor: %s\n", name);
        return false;
    }
    const auto& rec = ar.require(name);
    if (rec.kind != Fitq2Kind::Packed) {
        std::fprintf(stderr, "fitq2_dump: %s is not a packed tensor\n", name);
        return false;
    }
    const auto& spec = FITQ2_CODE_TABLE[code_idx_from_id(rec.code_id)];
    const int64_t N = rec.shape[0], K = rec.shape[1];
    const size_t st_bytes = packed_stream_bytes(spec, (size_t)N, (size_t)K);
    const size_t have = ar.part_nbytes(name, "streams");
    if (have != st_bytes) {
        std::fprintf(stderr, "fitq2_dump: %s streams %zu != expected %zu\n", name, have, st_bytes);
        return false;
    }
    std::vector<uint8_t> st(st_bytes);
    ar.read_part(name, "streams", st.data(), st_bytes);
    std::vector<float> scales = srow_f32(ar, name, (size_t)N);

    std::vector<uint32_t> sins;
    if (rec.has_sign_in) {
        const size_t nw = ((size_t)K + 31u) / 32u;
        sins.resize(nw);
        ar.read_part(rec.sign_in, "bits", sins.data(), nw * sizeof(uint32_t));
    }
    std::vector<uint32_t> outs;
    const uint32_t* out_ptr = nullptr;
    size_t out_words = 0;
    if (rec.parts.count("out_signs")) {
        const size_t nw = ((size_t)N + 31u) / 32u;
        outs.resize(nw);
        ar.read_part(name, "out_signs", outs.data(), nw * sizeof(uint32_t));
        out_ptr = outs.data();
        out_words = nw;
    }
    const float unit = rec.has_unit ? rec.unit : spec.unit_f32();

    out.assign((size_t)N * (size_t)K, 0.f);
    reconstruct_unrotated_f32(
        spec, st.data(), st_bytes, scales.data(), (size_t)N,
        (size_t)N, (size_t)K,
        rec.rot_in, sins.empty() ? nullptr : sins.data(), sins.size(),
        rec.rot_out, out_ptr, out_words,
        out.data(), out.size(), unit);
    if (!quiet) {
        float mn = out[0], mx = out[0], abs = 0.f;
        for (float v : out) { mn = std::min(mn, v); mx = std::max(mx, v); abs += std::fabs(v); }
        std::printf("%s: code=%s shape=[%lld,%lld] rot_in=%u rot_out=%u min=% .6g max= % .6g absmean=% .6g\n",
                    name, rec.code.c_str(), (long long)N, (long long)K, rec.rot_in, rec.rot_out,
                    mn, mx, abs / (float)out.size());
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: fitq2_dump <model_dir> [--tensor NAME [--out FILE] [--bf16]]\n");
        return 2;
    }
    const std::string dir = argv[1];
    std::string tensor, out_path;
    bool bf16 = false, quiet = false, canonical = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) tensor = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--bf16") bf16 = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--canonical") canonical = true;
    }
    try {
        Fitq2ModelArchive ar;
        ar.open(dir, /*verify_signature=*/false, /*verify_shards=*/false);
        if (tensor.empty()) { manifest_summary(ar); return 0; }
        std::vector<float> out;
        if (canonical) {
            std::vector<int64_t> shape;
            std::string err;
            strata::q4lite::fitq2::GdnDims gdn;
            if (!strata::q4lite::fitq2::load_gdn_dims(dir, gdn, err)) {
                std::fprintf(stderr, "fitq2_dump: %s\n", err.c_str());
                return 1;
            }
            if (!strata::q4lite::fitq2::decode_canonical_f32(ar, tensor, out, shape, err, gdn)) {
                std::fprintf(stderr, "fitq2_dump: %s\n", err.c_str());
                return 1;
            }
            if (!quiet) {
                float mn = out[0], mx = out[0], abs = 0.f;
                for (float v : out) { mn = std::min(mn, v); mx = std::max(mx, v); abs += std::fabs(v); }
                std::printf("%s: canonical shape=[%lld", tensor.c_str(), (long long)shape[0]);
                for (size_t i = 1; i < shape.size(); ++i) std::printf(",%lld", (long long)shape[i]);
                std::printf("] n=%zu min=% .6g max= % .6g absmean=% .6g\n",
                            out.size(), mn, mx, abs / (float)out.size());
            }
        } else if (!decode_tensor(ar, tensor.c_str(), out, quiet)) {
            return 1;
        }
        if (!out_path.empty()) {
            FILE* f = std::fopen(out_path.c_str(), "wb");
            if (!f) { std::fprintf(stderr, "fitq2_dump: cannot open %s\n", out_path.c_str()); return 1; }
            if (bf16) {
                std::vector<uint16_t> b(out.size());
                for (size_t i = 0; i < out.size(); ++i) {
                    uint32_t u; std::memcpy(&u, &out[i], 4);
                    b[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
                }
                std::fwrite(b.data(), 2, b.size(), f);
            } else {
                std::fwrite(out.data(), 4, out.size(), f);
            }
            std::fclose(f);
            std::printf("wrote %s (%zu %s)\n", out_path.c_str(), out.size(), bf16 ? "bf16" : "f32");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fitq2_dump: %s\n", e.what());
        return 1;
    }
}
