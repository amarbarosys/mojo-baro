#!/usr/bin/env python3
"""Own-codec size study on a BAROST03 file (Mario 2026-09-24: "we can write our own codec").
usage: kvc_study.py BAROST03_FILE
For the int8 pool rows (per-row f32 scale, HD values each): the payload bytes of
  raw-w       : rows requantised to w bits (round(v * (2^(w-1)-1) / 127)), bit-packed, scales kept
  ent-w       : the same symbols, order-0 entropy per (layer, K/V, head, channel) + CDF tables
  cg-style-w  : CacheGen's normalisation (per-token max over the 1024 channels of the dequantised
                values, then w-bit levels), per-channel entropy
and the mean absolute requantisation error relative to the row scale, for w in 4, 5, 6, 8.
Sizes exclude the fixed part (header, ids, conv, SSM: shipped as is) and count scales as f32.
"""
import math, sys
import numpy as np
NAT, NKVH, HD, KVPAGE = 8, 4, 256, 128
KVHSTR = KVPAGE * HD + KVPAGE * 4

def ent_bits(counts):
    c = counts.astype(np.float64); n = c.sum(axis=-1, keepdims=True); p = c / np.maximum(n, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)
    return float((h * n[..., 0]).sum())

def main():
    raw = np.fromfile(sys.argv[1], dtype=np.uint8)
    pos, conv_n, ssm_n, kv_n = (int(x) for x in raw[8:40].view(np.int64))
    fixed = 72 + 4 * pos + 4 * (conv_n + ssm_n)
    pages = -(-pos // KVPAGE)
    assert pages * NAT * NKVH * KVHSTR == kv_n and raw.size == fixed + 2 * kv_n
    vals = []; scales = []
    for kv in range(2):
        pool = raw[fixed + kv * kv_n: fixed + (kv + 1) * kv_n].reshape(pages, NAT, NKVH, KVHSTR)
        rows = pool[..., :KVPAGE * HD].reshape(pages, NAT, NKVH, KVPAGE, HD).view(np.int8)
        rows = rows.transpose(1, 2, 0, 3, 4).reshape(NAT, NKVH, pages * KVPAGE, HD)[:, :, :pos, :]
        sc = pool[..., KVPAGE * HD:].reshape(pages, NAT, NKVH, KVPAGE, 4).view(np.float32)
        sc = sc.transpose(1, 2, 0, 3, 4).reshape(NAT, NKVH, pages * KVPAGE)[:, :, :pos]
        vals.append(rows); scales.append(sc)
    v = np.stack(vals)            # [2, NAT, NKVH, pos, HD] int8
    s = np.stack(scales)          # [2, NAT, NKVH, pos] f32
    nvals = v.size; scale_bytes = s.size * 4
    print(f"file {raw.size} pos {pos} fixed {fixed} int8_values {nvals} scale_bytes {scale_bytes}")
    print(f"BAROST03 kv bytes {nvals + scale_bytes} (the number to beat: 585.3 MB whole file)")
    x = v.astype(np.float32) * s[..., None]   # dequantised
    for w in (4, 5, 6, 8):
        mx = 2 ** (w - 1) - 1
        q = np.rint(v.astype(np.float32) * mx / 127).astype(np.int64)
        err = np.abs(q * (127 / mx) - v).mean() / 127
        sym = (q + mx).reshape(2 * NAT * NKVH, pos, HD)
        counts = np.stack([np.apply_along_axis(lambda col: np.bincount(col, minlength=2 * mx + 1), 0, g) for g in sym]).transpose(0, 2, 1)
        hb = ent_bits(counts)
        cdf = 2 * NAT * NKVH * HD * (2 * mx + 1) * 2
        print(f"w={w}: raw {nvals * w // 8 + scale_bytes} B ({(nvals + scale_bytes) / (nvals * w / 8 + scale_bytes):.2f}x) | ent-per-channel {math.ceil(hb / 8) + cdf + scale_bytes} B ({(nvals + scale_bytes) / (hb / 8 + cdf + scale_bytes):.2f}x, {hb / nvals:.2f} bits/val) | mean |err| {err:.4f} of row scale")
    # CacheGen-style: per-token max over the NKVH x HD = 1024 channels of a layer (their 1024 too)
    for w in (5,):
        mx = 2 ** (w - 1) - 1  # 15 -> 31 levels; CacheGen L2 uses 33
        xt = x.transpose(0, 1, 3, 2, 4).reshape(2 * NAT, pos, NKVH * HD)  # [16, pos, 512]
        m1 = np.abs(xt).max(axis=-1, keepdims=True); m1[m1 == 0] = 1
        q = np.rint(xt / m1 * mx).astype(np.int64) + mx
        counts = np.stack([np.apply_along_axis(lambda col: np.bincount(col, minlength=2 * mx + 1), 0, g) for g in q]).transpose(0, 2, 1)
        hb = ent_bits(counts)
        cdf = 2 * NAT * NKVH * HD * (2 * mx + 1) * 2
        print(f"cg-style w={w}: ent-per-channel {math.ceil(hb / 8) + cdf + pos * 2 * NAT * 2} B ({(nvals + scale_bytes) / (hb / 8 + cdf + pos * 2 * NAT * 2):.2f}x, {hb / nvals:.2f} bits/val; per-token fp16 maxes)")
main()
