// fitq2_experts_pack.cpp - build <pack>/experts.bin + native_experts.txt from a FITQ v2 archive.
//
//   fitq2_experts_pack <fitq_model_dir> <out_pack_dir> [q4_k|q5_k|q6_k|q8_0]
//
// Interim expert path: the q4_lite engine's native expert source speaks ggml-blocked blobs
// (native_experts.txt + experts.bin).  Each FITQ expert (gate_up [1024,2048] fused, down
// [2048,512]) is decoded through the FITQ2 codec to F32 (unrotated, canonical) and re-blocked
// with ggml's quantizer (default Q4_K) into the engine's blob layout:
//
//   blob = [ gate rows (n_ff x n_embd) | up rows (n_ff x n_embd) | down rows (n_embd x n_ff) ]
//
// rows are engine-order rows of length n_embd (K, contiguous), exactly what native_fmt() /
// iq_kernels expects for a ggml type.  experts.bin = layer * n_expert * blob_bytes + expert * blob_bytes.
#include "fitq2_canonical.hpp"

#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::q4lite::fitq2;

static const int kLayers = 40;
static const int kExpert = 256;
static const int kEmbd = 2048;
static const int kFF = 512;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: fitq2_experts_pack <fitq_model_dir> <out_pack_dir> [q4_k|q5_k|q6_k|q8_0] [layers a:b]\n");
        return 2;
    }
    const std::string model_dir = argv[1];
    const std::string out_dir = argv[2];
    std::string tname = argc > 3 ? argv[3] : "q4_k";
    int l0 = 0, l1 = kLayers;
    if (argc > 5 && std::string(argv[4]) == "layers") {
        const char* c = std::strchr(argv[5], ':');
        if (c) { l0 = std::atoi(argv[5]); l1 = std::atoi(c + 1); }
    }
    enum ggml_type ty = GGML_TYPE_Q4_K;
    if (tname == "q4_k") ty = GGML_TYPE_Q4_K;
    else if (tname == "q5_k") ty = GGML_TYPE_Q5_K;
    else if (tname == "q6_k") ty = GGML_TYPE_Q6_K;
    else if (tname == "q8_0") ty = GGML_TYPE_Q8_0;
    else { std::fprintf(stderr, "fitq2_experts_pack: unknown type %s\n", tname.c_str()); return 2; }

    Fitq2ModelArchive ar;
    try {
        ar.open(model_dir, false, false);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fitq2_experts_pack: open %s: %s\n", model_dir.c_str(), e.what());
        return 1;
    }
    ggml_quantize_init(ty);
    const size_t row_g = ggml_row_size(ty, kEmbd);
    const size_t row_d = ggml_row_size(ty, kFF);
    const size_t gate_bytes = (size_t) kFF * row_g;
    const size_t down_bytes = (size_t) kEmbd * row_d;
    const size_t blob = 2 * gate_bytes + down_bytes;
    std::printf("type %s (%d): row_g %zu row_d %zu blob %zu B, layer %zu B, total %.2f GB\n",
                tname.c_str(), (int) ty, row_g, row_d, blob, (size_t) kExpert * blob,
                (double) kLayers * kExpert * blob / 1e9);

    const std::string bin_path = out_dir + "/experts.bin";
    const std::string bin_tmp = bin_path + ".tmp";
    FILE* fo = std::fopen(bin_tmp.c_str(), "wb");
    if (!fo) { std::fprintf(stderr, "fitq2_experts_pack: cannot open %s\n", bin_tmp.c_str()); return 1; }
    std::vector<char> blob_buf(blob);
    int nfail = 0;
    for (int L = l0; L < l1; ++L) {
        const uint64_t layer_off = (uint64_t) L * kExpert * blob;
        for (int E = 0; E < kExpert; ++E) {
            const std::string key_gu = "model.language_model.layers." + std::to_string(L) +
                                       ".mlp.experts." + std::to_string(E) + ".gate_up";
            const std::string key_dn = "model.language_model.layers." + std::to_string(L) +
                                       ".mlp.experts." + std::to_string(E) + ".down";
            if (!ar.has(key_gu) || !ar.has(key_dn)) {
                std::fprintf(stderr, "fitq2_experts_pack: layer %d expert %d: missing FITQ tensor\n", L, E);
                ++nfail;
                continue;
            }
            std::vector<float> gu, dn;
            try {
                gu = detail::decode_coded(ar, key_gu, ar.require(key_gu));
                dn = detail::decode_coded(ar, key_dn, ar.require(key_dn));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "fitq2_experts_pack: layer %d expert %d: %s\n", L, E, e.what());
                ++nfail;
                continue;
            }
            if (gu.size() != (size_t) 2 * kFF * kEmbd || dn.size() != (size_t) kEmbd * kFF) {
                std::fprintf(stderr, "fitq2_experts_pack: layer %d expert %d: bad shapes %zu / %zu\n",
                             L, E, gu.size(), dn.size());
                ++nfail;
                continue;
            }
            const size_t n1 = ggml_quantize_chunk(ty, gu.data(), blob_buf.data(), 0, kFF, kEmbd, nullptr);
            const size_t n2 = ggml_quantize_chunk(ty, gu.data() + (size_t) kFF * kEmbd, blob_buf.data() + gate_bytes,
                                                  0, kFF, kEmbd, nullptr);
            const size_t n3 = ggml_quantize_chunk(ty, dn.data(), blob_buf.data() + 2 * gate_bytes, 0, kEmbd, kFF, nullptr);
            if (n1 != gate_bytes || n2 != gate_bytes || n3 != down_bytes) {
                std::fprintf(stderr, "fitq2_experts_pack: layer %d expert %d: quantize wrote %zu/%zu/%zu\n",
                             L, E, n1, n2, n3);
                ++nfail;
                continue;
            }
            const long off = (long) (layer_off + (uint64_t) E * blob);
            if (fseeko(fo, off, SEEK_SET) != 0 || std::fwrite(blob_buf.data(), 1, blob, fo) != blob) {
                std::fprintf(stderr, "fitq2_experts_pack: write failed at layer %d expert %d\n", L, E);
                std::fclose(fo);
                return 1;
            }
            if (E % 32 == 31) {
                std::printf("layer %d expert %d/%d\n", L, E + 1, kExpert);
                std::fflush(stdout);
            }
        }
    }
    std::fclose(fo);
    if (nfail) {
        std::fprintf(stderr, "fitq2_experts_pack: %d expert tensors failed, not renaming\n", nfail);
        return 1;
    }
    if (std::rename(bin_tmp.c_str(), bin_path.c_str()) != 0) {
        std::fprintf(stderr, "fitq2_experts_pack: rename failed\n");
        return 1;
    }
    // native_experts.txt v1: layer gu_type d_type offset blob
    const std::string lay_path = out_dir + "/native_experts.txt";
    const std::string lay_tmp = lay_path + ".tmp";
    FILE* fl = std::fopen(lay_tmp.c_str(), "w");
    if (!fl) { std::fprintf(stderr, "fitq2_experts_pack: cannot open %s\n", lay_tmp.c_str()); return 1; }
    std::fprintf(fl, "# strata native experts v1 (n_expert %d) -- fitq2_experts_pack (%s)\n", kExpert, tname.c_str());
    for (int L = 0; L < kLayers; ++L) {
        std::fprintf(fl, "%d %d %d %llu %zu\n", L, (int) ty, (int) ty,
                     (unsigned long long) ((uint64_t) L * kExpert * blob), blob);
    }
    std::fclose(fl);
    std::rename(lay_tmp.c_str(), lay_path.c_str());
    std::printf("wrote %s (%.2f GB) + native_experts.txt\n", bin_path.c_str(),
                (double) kLayers * kExpert * blob / 1e9);
    return 0;
}
