#!/usr/bin/env python3
"""fitq2_pack_finish.py - finish a FITQ v2 q4_lite pack into a servable native pack.

fitq2_pack (cmake target strata-fitq2-pack) writes <pack>/dense.bin + index.txt with every
dense tensor in its pack kind (BF16 / F32 / F16).  As soon as a pack carries
native_experts.txt (from fitq2_experts_pack) the engine loads it as a NATIVE PACK: it
serves the projection matrices that have native kernels (attn_qkv, attn_gate, ssm_out,
attn_{q,k,v,output}, ffn_{gate,up,down}_shexp -- 250 of them for Qwen4-35B-A3B) from the
--native / --native-dense-gguf GGUF, and requires the pack rows for those names to be
zero-byte placeholder rows (kind 0, code_bits 0).  A BF16 row there aborts the load with
"native dense: incompatible matrix <name>".

This tool does the two finishing steps in one go:

  1. writes <out.gguf>: a complete trunk-view GGUF whose metadata KV block is copied
     verbatim from a Qwen4 trunk GGUF (--meta-from: e.g. the trunk view built with
     terminal/tools/qwen4_split_gguf.py from any published Qwen4 GGUF, or a Qwen4 GGUF
     that already has the 40-layer trunk layout), whose eligible projection matrices are
     re-quantized to Q8_0 from the pack's decoded rows, and whose other tensors keep the
     pack kind (F32 / F16 / BF16) so the file stays a complete trunk view;
  2. rewrites the eligible rows of <pack>/index.txt into native placeholder rows
     (`name 0 0 0 0 0 0 ne0 ne1 8 0 32 0 0 0 0 0 0 0`), keeping the full index as
     index.txt.pre-placeholder.bak (the GGUF is built from the full index, so re-running
     needs that backup restored);
  3. optionally copies a tokenizer dir (--tokenizer DIR) to <pack>/tokenizer/.

Typical run after fitq2_pack + fitq2_experts_pack:

  python3 terminal/tools/fitq2_pack_finish.py /path/to/pack \
      --meta-from /path/to/trunk40.gguf --out /path/to/pack/native.gguf \
      [--tokenizer /path/to/tokenizer]

then:

  strata --pack /path/to/pack --native /path/to/pack/native.gguf \
         --native-dense-gguf /path/to/pack/native.gguf \
         --ple-gguf <Qwen4 shard with per_layer_token_embd.weight> \
         --expert-profile <STRP profile> --spec 2 --prefill 4096 ...

Notes: not for redistribution of the model itself; it only re-packages tensors already
present in the FITQ archive (see the FITQ model's own license).
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys

import numpy as np

GGUF_TYPE = {2: 0, 4: 30, 5: 1}  # pack kind -> ggml type (F32 / BF16 / F16)
GGML_Q8_0 = 8

# native-served q4_lite projection matrices (same set the engine serves natively; see
# engine/src/core/native_dense.cpp served_names).  blk.1.ple_key.weight is the PLE key the
# engine keeps in the pack arena (native dense refuses BF16 rows only for the real matrices).
SUFFIXES = [".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
            ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
            ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
            ".attn_q_a.weight", ".attn_q_b.weight", ".attn_kv_a_mqa.weight",
            ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
            ".ffn_routed_down.weight", ".ffn_routed_up.weight",
            ".hc_attn_fn.weight", ".hc_ffn_fn.weight",
            ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight",
            ".indexer_compressor_gate.weight", ".indexer_compressor_value.weight",
            ".engram_kv.weight", ".nextn.eh_proj.weight"]


def eligible(name: str) -> bool:
    if not name.startswith("blk."):
        return False
    if name == "blk.1.ple_key.weight":
        return False
    return any(name.endswith(s) for s in SUFFIXES)


def q8_0_from_bf16(raw: bytes, n: int) -> bytes:
    """ggml Q8_0 blocks: fp16 scale + 32 int8, scale = amax/127, round-half-away-from-zero."""
    assert n % 32 == 0
    w = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    f = w.view("<f4").astype(np.float32)
    nb = n // 32
    b = f.reshape(nb, 32)
    amax = np.abs(b).max(axis=1).astype(np.float32)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.sign(b) * np.floor(np.abs(b) * inv[:, None] + 0.5)
    q = np.clip(q, -127, 127).astype(np.int8)
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = d.astype("<f2").view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def read_prefix(path: str):
    """The GGUF header + metadata KV block of `path` (magic .. last KV value), raw bytes."""
    with open(path, "rb") as fh:
        head = fh.read(24)
        if len(head) < 24:
            raise SystemExit("%s: too short for a GGUF header" % path)
        magic, ver, ntensors, nkv = struct.unpack("<IIQQ", head)
        if magic != 0x46554747:
            raise SystemExit("%s: bad GGUF magic %#x" % (path, magic))
        if ver != 3:
            raise SystemExit("%s: GGUF version %d (expected 3)" % (path, ver))

        def u32():
            return struct.unpack("<I", fh.read(4))[0]

        def u64():
            return struct.unpack("<Q", fh.read(8))[0]

        scalar_w = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _ in range(nkv):
            klen = u64()
            fh.read(klen)
            t = u32()
            if t == 8:  # STRING
                fh.read(u64())
            elif t == 9:  # ARRAY
                et = u32()
                n = u64()
                if et == 8:
                    for _ in range(n):
                        fh.read(u64())
                elif et in scalar_w:
                    fh.read(scalar_w[et] * n)
                else:
                    raise SystemExit("%s: bad array element type %d" % (path, et))
            elif t in scalar_w:
                fh.read(scalar_w[t])
            else:
                raise SystemExit("%s: bad metadata value type %d" % (path, t))
        kv_end = fh.tell()
    with open(path, "rb") as fh:
        return fh.read(kv_end), nkv


PLACEHOLDER_TAIL = "8 0 32 0 0 0 0 0 0 0"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pack", help="pack dir (dense.bin + full index.txt)")
    ap.add_argument("--meta-from", required=True, help="Qwen4 trunk GGUF whose metadata KV block is copied")
    ap.add_argument("--out", required=True, help="output native GGUF")
    ap.add_argument("--gguf-only", action="store_true", help="do not rewrite index.txt placeholders")
    ap.add_argument("--tokenizer", help="copy this tokenizer dir into <pack>/tokenizer/")
    ap.add_argument("--keep-full-index", action="store_true",
                    help="keep a copy of the full index as index.txt.full (default: only .pre-placeholder.bak)")
    a = ap.parse_args()

    index_path = os.path.join(a.pack, "index.txt")
    dense = os.path.join(a.pack, "dense.bin")
    if not os.path.exists(index_path) or not os.path.exists(dense):
        raise SystemExit("%s: needs index.txt and dense.bin" % a.pack)
    rows = []
    lines = open(index_path).read().splitlines()
    for ln in lines:
        if ln.startswith("#") or not ln.strip():
            continue
        p = ln.split()
        if len(p) != 19:
            raise SystemExit("index.txt: row %r has %d fields (expected 19)" % (p[0], len(p)))
        rows.append({"name": p[0], "kind": int(p[2]), "dst_off": int(p[5]), "dst_bytes": int(p[6]),
                     "ne0": int(p[7]), "ne1": int(p[8])})
    n_elig = sum(1 for r in rows if eligible(r["name"]))
    n_placeholder = sum(1 for r in rows if eligible(r["name"]) and r["kind"] == 0)
    if n_elig and n_placeholder == n_elig:
        raise SystemExit(
            "index.txt already stores the %d native-served matrices as placeholder rows.\n"
            "Restore the full index first (index.txt.pre-placeholder.bak) -- the GGUF is built "
            "from the full pack rows." % n_elig)
    if n_placeholder:
        raise SystemExit("index.txt has %d/%d placeholder rows for native-served matrices; "
                         "restore the full index first" % (n_placeholder, n_elig))
    print("pack rows: %d  (%d native-served)" % (len(rows), n_elig))
    if os.path.getsize(dense) < max(r["dst_off"] + r["dst_bytes"] for r in rows):
        raise SystemExit("dense.bin is shorter than the index rows claim")

    prefix, nkv = read_prefix(a.meta_from)
    align = 32
    new_prefix = prefix[:8] + struct.pack("<Q", len(rows)) + prefix[16:]

    infos = bytearray()
    off = 0
    plan = []
    n_q8 = 0
    for r in rows:
        n = r["ne0"] * (r["ne1"] if r["ne1"] > 0 else 1)
        elem = {0: 4, 1: 2, 30: 2}
        if eligible(r["name"]) and r["kind"] in (4, 2, 5) and r["ne0"] % 32 == 0 and r["ne1"] > 0:
            gtype, nbytes = GGML_Q8_0, (n // 32) * 34
            n_q8 += 1
        else:
            if r["kind"] not in GGUF_TYPE:
                raise SystemExit("%s: pack kind %d has no GGUF equivalent" % (r["name"], r["kind"]))
            gtype = GGUF_TYPE[r["kind"]]
            nbytes = n * elem[gtype]
        if nbytes != r["dst_bytes"] and gtype != GGML_Q8_0:
            raise SystemExit("%s: %d bytes vs index %d" % (r["name"], nbytes, r["dst_bytes"]))
        dims = [r["ne0"]] + ([r["ne1"]] if r["ne1"] > 0 else [])
        infos += struct.pack("<Q", len(r["name"])) + r["name"].encode()
        infos += struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", off)
        plan.append((r, gtype, n, nbytes))
        off = (off + nbytes + align - 1) // align * align
    print("q8_0 tensors: %d   data bytes: %.2f GiB" % (n_q8, off / 2**30))

    hdr_len = len(new_prefix) + len(infos)
    pad = (-hdr_len) % align
    tmp_out = a.out + ".part"
    with open(tmp_out, "wb") as out, open(dense, "rb") as db:
        out.write(new_prefix)
        out.write(infos)
        out.write(b"\0" * pad)
        for i, (r, gtype, n, nbytes) in enumerate(plan):
            db.seek(r["dst_off"])
            if gtype == GGML_Q8_0:
                raw = db.read(r["dst_bytes"])
                if r["kind"] != 4:
                    if r["kind"] == 2:
                        f = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                    else:
                        f = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                    u = f.astype("<f4").view("<u4")
                    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
                    raw = bf.tobytes()
                out.write(q8_0_from_bf16(raw, n))
            else:
                left = r["dst_bytes"]
                while left > 0:
                    chunk = db.read(min(left, 8 << 20))
                    if not chunk:
                        raise SystemExit("dense.bin ended inside " + r["name"])
                    out.write(chunk)
                    left -= len(chunk)
            tail = (-nbytes) % align
            if tail:
                out.write(b"\0" * tail)
            if i % 100 == 0:
                print("  %d/%d %s" % (i, len(plan), r["name"]), flush=True)
    os.replace(tmp_out, a.out)
    print("wrote %s (%d bytes)" % (a.out, os.path.getsize(a.out)))

    if not a.gguf_only:
        bak = index_path + ".pre-placeholder.bak"
        if not os.path.exists(bak):
            shutil.copyfile(index_path, bak)
        if a.keep_full_index:
            shutil.copyfile(index_path, index_path + ".full")
        n = 0
        with open(index_path, "w") as fh:
            for ln in lines:
                if ln.startswith("#") or not ln.strip():
                    fh.write(ln + "\n")
                    continue
                p = ln.split()
                if eligible(p[0]):
                    fh.write("%s 0 0 0 0 0 0 %s %s %s\n" % (p[0], p[7], p[8], PLACEHOLDER_TAIL))
                    n += 1
                else:
                    fh.write(ln + "\n")
        print("index.txt: %d placeholder rows written (full index kept as %s)" % (n, os.path.basename(bak)))

    if a.tokenizer:
        dst = os.path.join(a.pack, "tokenizer")
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(a.tokenizer):
            src = os.path.join(a.tokenizer, fn)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(dst, fn))
        print("tokenizer: copied %s -> %s" % (a.tokenizer, dst))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
