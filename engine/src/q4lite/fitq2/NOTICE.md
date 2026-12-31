# Provenance of engine/src/q4lite/fitq2/

This directory is a port of the FITQ v2 model format (safetensors + fitq_manifest.json)
into Strata's q4_lite (Qwen4-35B-A3B) pack format.

## Vendored files (Apache-2.0)

The following files are copied verbatim from **warpgrid**, the FITQ 2.0 reference
implementation distributed as `src/` alongside the FITQ model archives (Apache License,
Version 2.0; see `LICENSE-warpgrid-apache2.0.txt` in this directory):

  * fitq2_format.hpp        - manifest + tile code tables, decode_elem / reconstruct_*
  * fitq2_loader.hpp        - Fitq2ModelArchive (manifest, safetensors parts, PLE lookup)
  * fitq_format.hpp         - FITQ v1 format constants
  * fitq_loader.hpp         - FITQ v1 loader
  * json.hpp                - minimal JSON reader/writer
  * safetensors.hpp         - safetensors shard reader
  * win32_compat.hpp        - portability shims
  * models/qwen4/fitq_weights.hpp - Qwen4 tensor-name helpers

They are included unmodified so the decode path stays comparable with the reference
implementation.  All decode entities live in namespace `ink::fitq2`; nothing else in
Strata includes these headers.

## Strata additions (MIT, like the rest of the repository)

  * fitq2_canonical.hpp     - canonical q4_lite `blk.N.*` name map for Qwen4-35B-A3B,
                              the llama.cpp HF->GGUF conversion transforms (norm +1,
                              -exp(A_log), GDN V-head reorder) driven by the model's
                              config.json GDN dims, plain8 / exact / int8row decode
  * fitq2_dump.cpp          - host probe (manifest summary, raw or canonical tensor dump)
  * fitq2_pack.cpp          - dense pack writer (dense.bin + index.txt, pack index v3)
  * fitq2_experts_pack.cpp  - interim routed-expert blob packer (re-blocks the FITQ
                              experts into an engine ggml type with llama.cpp's
                              ggml_quantize_chunk; Q4_K by default)
