# FITQ v2 -> q4_lite pack converter (Qwen4-35B-A3B)

Host-side tools that turn a **FITQ v2** archive (safetensors shards + `fitq_manifest.json`,
e.g. `Qwen4-35B-A3B-FITQ2-2.75bpw`) into a pack the existing q4_lite engine serves.  No
engine source is changed: the output is a normal pack (`dense.bin` + `index.txt` v3 +
`experts.bin` + `native_experts.txt`) plus one Qwen4 trunk-view GGUF for the native-served
matrices.  Code: `engine/src/q4lite/fitq2/`; finisher: `terminal/tools/fitq2_pack_finish.py`.

Status: validated end-to-end on the RX 9060 XT (gfx1200) serving
`qwen4-35b-a3b-fitq2-2.75bpw` through `strata` (chat completions answer correctly,
33-42 tok/s with `--spec 2`).

## Pipeline

```bash
cd engine/src/q4lite/fitq2
# host tools (WARPGRID_METAL skips warpgrid's CUDA path); the experts packer needs ggml
g++ -std=c++20 -O2 -DWARPGRID_METAL -I . -o fitq2_pack fitq2_pack.cpp
g++ -std=c++20 -O2 -DWARPGRID_METAL -I . -I <llama.cpp>/ggml/include \
    -L <llama.cpp>/build/bin -Wl,-rpath,<llama.cpp>/build/bin \
    -o fitq2_experts_pack fitq2_experts_pack.cpp -lggml -lggml-base -lggml-cpu
# (cmake targets: strata-fitq2 = dump probe, strata-fitq2-pack = dense pack writer)

mkdir -p /path/pack
./fitq2_pack      <fitq_model_dir> /path/pack            # dense.bin + index.txt (all 901 rows)
./fitq2_experts_pack <fitq_model_dir> /path/pack         # experts.bin (Q4_K) + native_experts.txt

# finish: native GGUF (Q8_0 matrices, metadata from a Qwen4 trunk GGUF) + placeholder rows
python3 terminal/tools/fitq2_pack_finish.py /path/pack \
    --meta-from <qwen4-trunk40.gguf> --out /path/pack/native.gguf \
    [--tokenizer <dir with vocab.json>]
```

`<qwen4-trunk40.gguf>` is the 40-layer trunk view of a Qwen4-35B-A3B GGUF (e.g. built with
`terminal/tools/qwen4_split_gguf.py` from a published Qwen4 GGUF); the finisher copies its
metadata KV block and writes a complete trunk view whose 250 native-served projection
matrices are re-quantized to Q8_0 from the FITQ values.

Serve (the pack carries `native_experts.txt`, so it is a native pack):

```bash
strata --pack /path/pack --native /path/pack/native.gguf \
       --native-dense-gguf /path/pack/native.gguf \
       --ple-gguf <qwen4exp GGUF shard with per_layer_token_embd.weight> \
       --expert-profile <STRP profile> --spec 2 --prefill 4096 \
       --tokens 3710,284,760,62865,1020,47358,30 --max-new 8
```

`fitq2_pack_finish.py` keeps the full index as `index.txt.pre-placeholder.bak`; restore it
before re-running the finisher (the GGUF is built from the full rows).

## Format notes (normative source: warpgrid's `fitq2_format.hpp` / `fitq2_loader.hpp`)

* FITQ v2 = Hugging Face safetensors shards + `fitq_manifest.json` (per-tensor record with
  `kind` = packed | plain8 | exact | int8row, code id, tile rotation `rot_in`/`rot_out`,
  parts `streams` / `s_row` / `out_signs` / `data` / `u8`).  Packed tensors are decoded per
  16x16 tile with a code-specific nibble/fine-bit scheme and then un-rotated (inverse FWHT
  with a per-matrix sign vector `sign_in`).
* `s_row` may be F32, F16 or BF16.  `signs` entries are keyed by the base name
  (`L0.in.mlp.experts.10.down`, `HEAD.in.lm_head`), packed entries by the logical name.
* The archive keeps the base model's **HF tensor order**.

## Conversion transforms (why the rows are not raw FITQ values)

The engine's `blk.N.*` pack rows are in **llama.cpp GGUF-converted order**.  The converter
applies the same transforms as `llama.cpp/conversion/qwen.py`
(`Qwen3NextModel.modify_tensors` + `_LinearAttentionVReorderBase`) and
`conversion/qwen4exp.py`, using the GDN dims read from the FITQ archive's `config.json`
(`linear_num_key_heads`, `linear_num_value_heads`, `linear_key_head_dim`,
`linear_value_head_dim`; Qwen4-35B-A3B: 16, 32, 128, 128):

| transform | tensors |
|---|---|
| `w + 1` (zero-centred RMSNorm) | every `*norm.weight` **except** `linear_attn.norm.weight` (`ssm_norm`), plus `ple.norm_conv/norm_key/norm_query`, `indexer.q_layernorm/k_layernorm`, `output_hc_norm` |
| `A_log -> -exp(A_log)` | `blk.N.ssm_a` |
| GDN V-head reorder grouped -> tiled: `out[(v*K + k)*hd + d] = in[(k*VP + v)*hd + d]` (K = key heads, VP = value heads per key head) | `ssm_alpha` / `ssm_beta` (rows, `n_v_heads`), `ssm_dt.bias`, `ssm_conv1d` V rows `[qk_rows : qk_rows + v_rows]`, `attn_qkv` V rows `[qk_rows : qk_rows + v_rows]`, `attn_gate` all `v_rows` rows, `ssm_out` input columns (`v_rows`) |

`ple.conv1d` is not reordered (its name is not `linear_attn.*`) and QSA layers
(`self_attn.*`) are never reordered.  `fitq2_canonical.hpp` holds the table (`enum Xform`)
and the `load_gdn_dims()` reader; the reorder helpers throw when the configured dims do
not match a tensor, so a wrong `config.json` fails the pack build instead of writing
wrong weights.

## Engine seams this relies on (unchanged engine)

* **Native pack dense contract**: a pack that has `native_experts.txt` makes the engine
  serve the native-supported projection matrices from `--native` / `--native-dense-gguf`
  and skip their pack rows (log: `... canonical tensors skipped: served natively`).  The
  pack rows for those names must be zero-byte placeholders (kind 0, `code_bits == 0`);
  a BF16 row there fails with `native dense: incompatible matrix <name>`.  The native
  matrix types accepted are the `native_mmvq_supported()` ggml types (Q8_0 works).
* **Expert blob (interim)**: `fitq2_experts_pack` writes `experts.bin` as
  `layer * n_expert * blob_bytes + expert * blob_bytes`, one blob =
  `[gate | up | down]` (gate rows first, then up rows, then down), re-blocked with
  `ggml_quantize_chunk` to the engine's ggml type (default Q4_K,
  `native_experts.txt` v1: `<layer> <gu_type> <d_type> <offset> <blob_bytes>`).
* **token_embd.weight**: FITQ stores `embed_tokens` as int8row (per-row f16 scale + int8);
  the pack carries it as a BF16 row and the finisher keeps it BF16 in the GGUF
  (`native_head.cpp` / `NativeEmbed` accept BF16; `output.weight` BF16 is served as Q8_0).

## Limits / follow-ups

* q4_lite / Qwen4-35B-A3B only (tensor-name map, 40 layers, indexer/ple/hc suffixes);
  dims are read from `config.json`, everything else is asserted through the engine's own
  shape checks.
* Routed experts are **re-quantized to Q4_K** (18.1 GB) -- an interim path until native
  FITQ expert kernels (warpgrid's `kernels_fitq.hip` decoders) are ported.  Dense rows
  keep the FITQ values (BF16 pack rows, Q8_0 native matrices).
* The PLE n-gram table is still read from a qwen4exp GGUF (`--ple-gguf`); a FITQ PLE
  reader (the `ple.ple_embedding.*` shards + hash lookup in `fitq2_loader.hpp`) is the
  follow-up.
* The verification used an IQ3_S pack of the same base model as a reference: after the
  transforms above every dense tensor agrees with it (`corr 1.000000`, maxdiff 0.0 before
  BF16 rounding), which is how the missing transforms were found.

## Provenance

The FITQ decoder headers in `engine/src/q4lite/fitq2/` are vendored from **warpgrid**
(Apache-2.0, see `NOTICE.md` and `LICENSE-warpgrid-apache2.0.txt` there); the name map,
conversion transforms, pack writers and finisher are new code under the repository's MIT
license.
