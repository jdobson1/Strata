# FITQ v2 → Strata q4_lite port (Qwen4-35B-A3B)

Branch: `feat/fitq-qwen4` (off the v0.2.47 merge on `fork/prefix-reuse-v0219`).
Goal: run `Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw` (FITQ **v2** safetensors, 17 shards,
54.68 GB) in the Strata q4_lite engine, validate tokens/speed against the warpgrid reference
(`/media/ssd2/FITQ-test/warpgrid`, which served 8090).

## Reference implementation (verbatim source of the format)

- `/media/ssd2/FITQ-test/warpgrid/src/fitq2_format.hpp` — v2 code table, tile decode, manifest +
  safetensors loading, `reconstruct_rotated_f32`, FWHT rotation + signs.
- `src/fitq2_loader.hpp` — `Fitq2ModelArchive` (open / require / part_ptr / read_part / …).
- `src/models/qwen4/fitq_weights.hpp` — Qwen4 name mapping, packed-layer expert helpers.
- `src/rocm/kernels_fitq.hip`, `src/rocm/quant_skeleton.hpp` — ROCm decode kernels (GPU path).

## The model (measured)

- 17 shards, 54.68 GB; `fitq_manifest.json` = 33,316 entries: packed 21,372 · signs 11,944
  (the earlier 76,386 was the safetensors tensor count, not the manifest).
- Packed codes: fq2p5 8,700 · fq3 6,731 · fq2 3,352 · fq3p5 1,026 · fq6 664 · fq1p75 505 ·
  fq1p5 139 · fq5 101 · fq4p5 71 · fq4 43 · fq5p5 40.
- Kinds: `packed` (streams + s_row [+ out_signs] + a 1-D `sign_in` entry), `exact` (BF16),
  `plain8` (1 B/elem), `int8row` (embedding), `signs`.
- Per layer (40): `linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight`,
  `mlp.shared_expert.{gate,up,down}_proj.weight`, `mlp.experts.{e}.{down,gate_up}`,
  `mlp.gate.weight`, `mlp.shared_expert_gate.weight`, `*_hyper_connection.*`,
  `linear_attn.{A_log,conv1d.weight,dt_bias,in_proj_a,in_proj_b,norm.weight}`.
- Non-layer: `model.language_model.embed_tokens.weight` (int8row), `lm_head.weight` (fq5),
  `hyper_connection_mixer.*`, `mtp.*`, `model.visual.*` (vision tower, fq6/exact).

## Strata seam in v0.2.47 (what the engine actually is)

- The q4_lite shape is the **generic `strata` engine** built with `-DSTRATA_GEOMETRY=q4_lite`
  (geometry header `engine/include/strata/core/geometries/q4_lite.hpp`). Upstream commit
  `153ab922e` retired the old q4lite engine files; `engine/src/q4lite/` keeps only reader/codec/
  CPU-MoE helpers.
- Working input path today (validated on the IQ3_S GGUF pack): a pack dir
  (`index.txt`, `dense.bin`, `native_experts.txt`) + a "native" GGUF source
  (`--native`, `--native-dense-gguf`, `--ple-gguf`), optional `--expert-profile` (STRP).
  Canonical tensor names are `blk.<N>.<suffix>` — see `engine/src/core/layout.cpp check_one`.
- No FITQ code existed in Strata before this branch (`grep -ri fitq` = 0 hits in v0.2.47).

## FITQ2 → canonical name map (layer N; shapes are FITQ `[K,N]`, canonical `[N,K]` → transpose)

| FITQ2 (layer N)                                        | canonical `blk.N.…`     | note |
|--------------------------------------------------------|-------------------------|------|
| `linear_attn.in_proj_qkv.weight` [8192,2048] fq4        | `attn_qkv.weight`       | transposed |
| `linear_attn.in_proj_z.weight` [4096,2048] fq4          | `attn_gate.weight`      | transposed |
| `linear_attn.out_proj.weight` [2048,4096] fq6           | `ssm_out.weight`        | transposed |
| `linear_attn.conv1d.weight` [8192,1,4] exact            | `ssm_conv1d.weight`     | reshape [4,8192] |
| `linear_attn.A_log` [32] exact                          | `ssm_a`                 | |
| `linear_attn.dt_bias` [32] exact                        | `ssm_dt.bias`           | |
| `linear_attn.in_proj_a.weight` [32,2048] exact          | `ssm_alpha.weight`      | transposed |
| `linear_attn.in_proj_b.weight` [32,2048] exact          | `ssm_beta.weight`       | transposed |
| `linear_attn.norm.weight` [128] exact                   | `ssm_norm.weight`       | |
| `mlp.gate.weight` [256,2048] exact                      | `ffn_gate_inp.weight`   | transposed |
| `mlp.shared_expert.gate_proj.weight` [512,2048] fq4     | `ffn_gate_shexp.weight` | transposed |
| `mlp.shared_expert.up_proj.weight` [512,2048] fq4       | `ffn_up_shexp.weight`   | transposed |
| `mlp.shared_expert.down_proj.weight` [2048,512] plain8  | `ffn_down_shexp.weight` | transposed |
| `mlp.shared_expert_gate.weight` [1,2048] exact          | `ffn_gate_inp_shexp.weight` | BF16 |
| `attn_hyper_connection.hc_norm.weight` [8192] exact     | `hc_attn_norm.weight`   | |
| `attn_hyper_connection.input_mix_weight_down` [256,8192] plain8 | `hc_attn_down.weight` | transposed |
| `attn_hyper_connection.input_mix_weight_up` [8192,256] plain8   | `hc_attn_up.weight`   | transposed |
| `attn_hyper_connection.block_inject_weight` [4,8192] exact      | `hc_attn_inject.weight` | transposed |
| `mlp_hyper_connection.*` (same 4)                        | `hc_ffn_*`              | same pattern |
| `mlp.experts.{e}.gate_up` [1024,2048] packed             | expert gate+up (fused)  | split → gate/up 512×2048 each |
| `mlp.experts.{e}.down` [2048,512] packed                 | expert down             | |

Non-layer: `lm_head.weight` → head; `model.language_model.embed_tokens.weight` → PLE/token table
(int8row); `mtp.*` → MTP block; `model.visual.*` → vision tower (out of scope for the text spike).

## Status

- ✅ P1 (standalone probe): decode + rotation FWHT verified against the real weights
  (`lm_head` fq5 [248320,2048], expert fq2p5 [2048,512]).
- ✅ P2.1 (this branch, `feat/fitq-qwen4`):
  - `engine/src/q4lite/fitq2/` — vendored warpgrid reference headers, unmodified
    (`fitq2_format.hpp`, `fitq2_loader.hpp`, `safetensors.hpp`, `json.hpp`, `win32_compat.hpp`,
    plus `fitq_format.hpp`/`fitq_loader.hpp` which `models/qwen4/fitq_weights.hpp` includes).
  - `engine/src/q4lite/fitq2/fitq2_dump.cpp` — host tool: manifest summary; decode any packed
    tensor to F32/BF16 (`--tensor … --out … [--bf16]`).
  - cmake target `strata-fitq2` (host-only; `-DWARPGRID_METAL`).
  - verified: builds; manifest summary prints 33,316 tensors; decodes
    `model.language_model.layers.0.mlp.experts.0.down` (fq2 [2048,512]) in 0.29 s.
- ⏳ P2.2 (next): the FITQ2 → q4_lite tensor provider.
  1. **Dense tensors** (all non-expert tensors): decode on the host at load to BF16/F32 —
     feed through the pack path (`dense.bin` + `index.txt`) or a new resolver in
     `native_dense.cpp`/`weights`.
  2. **Experts** (the 32B params): cannot be materialized (BF16 = 64 GB). Must stay FITQ-packed
     and be decoded by kernels: port `kernels_fitq.hip` decoders into
     `engine/src/kernels/cuda/` (HIP) and wire them into the expert-cache / MoE grouped GEMM
     path (`expert_source.cpp`, `native_experts.txt` fmt id, `iq_kernels.cu`).
  3. PLE/embedding (`int8row`) and the `plain8`/`exact` kinds → BF16 at load.
  4. Validate: tokens/int64 logits vs the warpgrid 8090 reference on fixed prompts.
- ⏳ P3: build gfx1200 (RX 9060 XT) and gfx1100 engines from this branch, serve on 8090,
  compare with the FITQ reference (bench scripts in `/media/ssd2/FITQ-test`).

## Notes / constraints discovered

- The IQ3_S GGUF pack path (trunk40 + iq_pack) works in this same engine (44 tok/s full VRAM
  cache, 27 tok/s 0-slot streaming on the RX 7900 XTX) — the pack/native plumbing is the
  template for the FITQ provider.
- `tools/iq_pack.py` (`--gguf … --out … --compat-bf16`) is the reference writer for the pack
  (`index.txt` v3 + `dense.bin` + `native_experts.txt`).
- The engine's `--expert-cache 0` now means *auto*; force 0-slot with `--vram-reserve-mib`.
- Build fix needed on v0.2.47 without hipBLASLt (this box): `own_tuning_dir()` must exist
  outside the `STRATA_HIPBLASLT_AVAILABLE` block (upstream bug in `engine/src/prefill/gemm.cu`).

## P2.2 progress (2026-12-30 evening)

- `fitq2_canonical.hpp`: full q4_lite map — 30 GDN layers (linear_attn.*) + 10 QSA layers
  (3,7,11,…,39: self_attn.q/k/v/o_proj, q/k_norm, indexer.index_qk_proj split 512+128 →
  indexer.q_proj/indexer.k_proj), layer-1 PLE block (ple_key/ple_value/ple_conv1d/ple_norm_*),
  output_hc_down/up/norm (hyper_connection_mixer), lm_head. All shapes match layout.cpp.
- `fitq2_pack.cpp` (`strata-fitq2-pack`-style host tool, built with g++): writes the dense pack
  the engine loads — `dense.bin` + `index.txt` v3 (19-col rows) with engine FORM kinds
  (2=F32 norms/ssm scalars, 5=F16 ple_conv1d, 4=BF16 everything else).
  Run: `fitq2_pack <fitq_model_dir> <out_pack_dir>` → **900 tensors, dense.bin 4.32 GiB**
  at `/home/jeffadmin/models/qwen4-fitq2/pack/` (index.txt 83 KB, pool 4,636,955,136 B).
- Engine check (`Strata-src/build-gfx1100/strata --pack … --no-ple`): index parsed, the engine
  asks for the 4.64 GB dense arena in VRAM — OOM on GPU0 because the 95B server holds it
  (274 MiB free). Load not yet smoke-tested on a free GPU (needs 8080 or warpgrid paused).
- NOT yet written to the pack: experts (mlp.experts.N.{down,gate_up}, 10,240 of each, mixed
  fq codes per tensor) and the PLE ngram table (ple.ple_embedding.ngram_embedding.shard_0..127
  [1250028,128] exact + layer_multipliers/ngram_heads_offsets/ngram_heads_vocab_sizes) —
  the engine wants the PLE table from --ple-gguf (per_layer_token_embd.weight) and the experts
  from a native source (native_experts.txt fmt ids = ggml types). token_embd.weight (int8row)
  also still needs a decoder.

## P2.3 — what the engine needs next (expert + PLE seams)

Engine check with the dense-only pack (`--pack ... --no-ple`):
`4422 MiB of weights loaded ... (0 canonical tensors skipped)` → then
`ArenaExpertSource: cannot open <pack>/experts.bin`.

Expert seams (all in the fork):

- `expert_layout.hpp` `ExpertLayout` + `NativeFmt` (`native_expert.hpp`): per layer `gu_type`/`d_type`
  (ggml type ids, or the synthetic `kNativeTypeQ4s = 150`), blob offsets, per-row bytes, act sizes.
- `expert_layout.cpp` parses `native_experts.txt`; v6 = `sk <layer> <expert> <gu_code> <dn_code> <dn_off>
  <body_bytes> [sxd_off]` (per-expert Q4S slabs: 256-B `Q4sBlobHeader` + raw body, `q4s_header.hpp`).
  That v6/sk per-expert-header pattern is the template for FITQ (per-expert codes differ!).
- FITQ expert facts: 40 layers x 256 experts; per expert `...mlp.experts.E.gate_up` [1024,2048] and
  `.down` [2048,512]; codes mixed per expert (fq2p5 42%, fq3 33%, fq2 16%, fq1p75/fq3p5/fq1p5 rest);
  every packed tensor has parts `streams`, `s_row`, `out_signs` + shared `sign_in` (per layer, per matrix);
  rot_in/rot_out = 128; `unit` per tensor; code table `FITQ2_CODE_TABLE` in `fitq2_format.hpp`
  (families v16_lin/v16_tern/u4_v8/q2/q3/q4/plain8, code_ids 20050..20065).
- warpgrid's layer bundle: `Qwen4FitqPackedLayerExperts` (fitq2_loader.hpp): `gu_streams` (concatenated over
  experts) + `gu_srow`, `gu_out_signs`, `gu_in_signs` (shared), `dn_*`, and `descs[256]`
  (`Qwen4FitqExpertDesc`: stream/srow/sign offsets, code id, words, unit).  That is the per-layer
  payload an engine expert blob wants; kernels: `rocm/kernels_fitq.hip`
  (`launch_fitq2_qwen4_moe_bf16`, `dispatch_fitq2_packed_linear`, `fitq2_unrotate_bf16_kernel`).
- Kernel ports needed: `engine/src/kernels/cuda/q4s_expert.cu` (Q4S MoE path, the closest template) and
  `engine/src/kernels/cpu/{native_expert.cpp,q4s_cpu.cpp}` (CPU pool).
- PLE: engine wants `--ple-gguf` holding `per_layer_token_embd.weight`; FITQ stores the n-gram table as
  `ple.ple_embedding.ngram_embedding.shard_0..127` ([1250028,128] exact) + `layer_multipliers[3]`,
  `ngram_heads_offsets[16]`, `ngram_heads_vocab_sizes[16]`; the lookup (h2/h3 hash, 16 heads, shard/row)
  is implemented in `fitq2_loader.hpp` (`ple_lookup_bf16`).  Two ways: materialise a PLE GGUF from the
  shards, or add a FITQ PLE reader to the engine.
- `token_embd.weight`: FITQ `embed_tokens` is int8row; decode to BF16 and append to the dense pack
  (warpgrid: `fitq_embed_int8row_bf16_kernel`; host decode in fitq2_format.hpp).

## P2.4 — FITQ2 pack SERVES correct output (2026-12-30 night)

Port 8090 runs `qwen4-35b-a3b-fitq2-2.75bpw` on the q4_lite engine again, now with
correct text: "The capital of France is Paris." (33-39 tok/s generate, 41.7 tok/s on a
400-token code answer with speculation accepting 37/75 drafts) on the RX 9060 XT (gfx1200, GPU1).

### Root cause of the earlier NaN / mojibake: missing HF->GGUF conversion transforms

The engine's `blk.N.*` pack rows are in **llama.cpp GGUF-converted order**, while a FITQ v2
archive keeps the base model's **HF order**. `conversion/qwen.py` (Qwen3NextModel +
`_LinearAttentionVReorderBase`, used by `conversion/qwen4exp.py`) applies, with
`linear_num_key_heads 16`, `linear_num_value_heads 32`, `linear_key_head_dim 128`,
`linear_value_head_dim 128` (K=16, VP=2):

* `norm.weight` -> `w + 1` for every `*norm.weight` **except** `linear_attn.norm.weight`
  (ssm_norm); `ple.norm_conv/norm_key/norm_query` and `indexer.q_layernorm/k_layernorm` too.
* `linear_attn.A_log` -> `-exp(A_log)` (canonical `blk.N.ssm_a`).
* GDN V-head reorder, grouped (k-major) -> tiled (v-major)
  `out[(v*K + k)*hd + d] = in[(k*VP + v)*hd + d]`:
  `in_proj_a` (ssm_alpha rows), `in_proj_b` (ssm_beta rows), `dt_bias` (32),
  `conv1d` V channel rows `[4096:8192]` (hd 128), `in_proj_qkv` V output rows `[4096:8192]`
  (attn_qkv, hd 128), `in_proj_z` all 4096 rows (attn_gate, hd 128),
  `out_proj` input columns 4096 (ssm_out, hd 128).  `ple.conv1d` is NOT reordered
  (name is not `linear_attn.*`). QSA layers (`self_attn.*`) are never reordered.

Implemented as `enum Xform` + `reorder_v_heads_rows/cols` in `fitq2_canonical.hpp`
(XF_ADD1, XF_SSMA, XF_G32, XF_CONV1D, XF_QKV_V, XF_GATE, XF_OUT_COLS).
Verification: every canonical dense row compared numerically against the IQ3_S pack
(Unsloth UD, same base model) -- `corr 1.000000`, `maxdiff 0.0` after the fix
(30 layers x {ssm_a, ssm_dt.bias, ssm_alpha, ssm_beta, ssm_conv1d}, all norm groups, and the
previously exact groups unchanged).  Before the fix: 150 GDN tensors + 83 norm tensors wrong.

Isolation ladder used (all on the same engine binary, prompt "What is The capital of France?"):
* IQ3_S pack -> "The capital of France is **Paris"  (reference, works)
* IQ3 pack dense + FITQ experts.bin (Q4_K) + FITQ native_experts.txt -> same answer
  => the Q4_K expert blob (`[gate|up|down]` rows, v1 native_experts.txt) is correct
* FITQ dense rows + IQ3 native dense + FITQ experts -> garbage  => dense rows were the bug.

### Serving setup (port 8090)

* pack `/home/jeffadmin/models/qwen4-fitq2/pack`: `dense.bin` (5,654,073,856 B), `index.txt`
  with the 250 native-served projection matrices rewritten to zero-byte placeholder rows
  (`code_bits == 0`), `experts.bin` (Q4_K, 40x256x1,769,472 B), `native_experts.txt` (v1),
  `tokenizer/` (copied from the IQ3_S pack).
* `trunk40-fitq.gguf` (4,347,804,096 B) = `fitq2_native_gguf.py <pack> trunk40-iq3_s.gguf out`:
  metadata from the IQ3 trunk GGUF, the 250 native matrices re-quantized Q8_0 from the fixed
  FITQ BF16 rows, token_embd/output BF16.  Passed as `--native` and `--native-dense-gguf`.
* PLE: `--ple-gguf` = the IQ3_S UD shard 2 (`per_layer_token_embd.weight`).
* gfx1200 rocBLAS/hipBLASLt Tensile data only exists in `/opt/rocm/core-10.2/lib`:
  profile `lib_dirs=['/opt/rocm/core-10.2/lib']`, env `LD_LIBRARY_PATH`,
  `ROCBLAS_TENSILE_LIBPATH=.../rocblas/library`, `HIPBLASLT_TENSILE_LIBDIR=.../hipblaslt/library`.
* unit `~/.config/systemd/user/strata-fitq2-8090.service` (HIP_VISIBLE_DEVICES=1),
  profile `~/.local/state/strata/launch/qwen4-fitq2-8090.json`
  (`--pack ... --native trunk40-fitq.gguf --native-dense-gguf trunk40-fitq.gguf
  --ple-gguf <shard2> --expert-profile .../expert-profile-uniform.bin --expert-cache 2048
  --prefill 4096 --vram-reserve-mib 1280 --kv int8 --spec 2 --max-context 32768 --kv-resident 32768`).
* CLI probe (same flags without the serve profile): prefill 6 tok 17.7 tok/s, decode 8 tok 21.8 tok/s,
  output ids 271 760 6511 314 9338 369 2972 57590 = "The capital of France is **Paris".
