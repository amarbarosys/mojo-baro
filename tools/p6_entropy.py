#!/usr/bin/env python3
"""Plan 13 step 24 (P6 sub-int8) design numbers: how far below a BAROST03 file can
a lossless or a fixed-rate format go? CPU only, one state file.

usage: p6_entropy.py BAROST03_FILE
BAROST03 (serve/engine.mojo save_state, BARO_KVQ=int8): header | int32 ids[pos] |
f32 conv | f32 ssm | K pool | V pool; a pool is pages x 8 attention layers x 4 kv
heads x KVHSTR bytes, KVHSTR = 128 rows x 256 int8 + a 512-byte page tail (128 f32
per-row scales). Only rows below pos are counted.

Prints, in bytes: the file; its fixed part; the int8 values and scales below pos;
the order-0 entropy of the int8 values per (layer, K/V, head) and per channel
(ideal code length, CDF tables costed at 2 bytes per entry); and a fixed-rate
int4 repack of the same values (values halved, scales unchanged).
"""
import math
import sys

import numpy as np

NAT, NKVH, HD, KVPAGE = 8, 4, 256, 128
TAIL = KVPAGE * 4
KVHSTR = KVPAGE * HD + TAIL


def entropy_bits(counts):
    n = counts.sum(axis=-1, keepdims=True)
    p = np.where(counts > 0, counts / np.maximum(n, 1), 1.0)
    return float(-(counts * np.log2(p)).sum())


def main():
    raw = np.fromfile(sys.argv[1], dtype=np.uint8)
    if raw[:8].tobytes() != b"BAROST03":
        raise SystemExit(f"FAIL input: {sys.argv[1]} is not BAROST03")
    pos, conv_n, ssm_n, kv_n = (int(x) for x in raw[8:40].view(np.int64))
    fixed = 72 + 4 * pos + 4 * (conv_n + ssm_n)
    pages = kv_n // (NAT * NKVH * KVHSTR)
    if pages * NAT * NKVH * KVHSTR != kv_n or raw.size != fixed + 2 * kv_n:
        raise SystemExit("FAIL layout: sizes do not match BAROST03 with KVHSTR 33280")
    vals_total = scales_total = 0
    h_group = h_chan = 0.0
    for kv in range(2):
        pool = raw[fixed + kv * kv_n: fixed + (kv + 1) * kv_n].reshape(pages, NAT, NKVH, KVHSTR)
        rows = pool[..., :KVPAGE * HD].reshape(pages, NAT, NKVH, KVPAGE, HD).view(np.int8)
        rows = rows.transpose(1, 2, 0, 3, 4).reshape(NAT, NKVH, pages * KVPAGE, HD)[:, :, :pos, :]
        vals_total += rows.size
        scales_total += NAT * NKVH * pos * 4
        sym = rows.astype(np.int64) + 128
        for a in range(NAT):
            for h in range(NKVH):
                s = sym[a, h]
                h_group += entropy_bits(np.bincount(s.ravel(), minlength=256)[None, :])
                idx = (np.arange(HD)[None, :] * 256 + s).ravel()
                h_chan += entropy_bits(np.bincount(idx, minlength=HD * 256).reshape(HD, 256))
    groups = 2 * NAT * NKVH
    ent_group = math.ceil(h_group / 8) + groups * 256 * 2
    ent_chan = math.ceil(h_chan / 8) + groups * HD * 256 * 2
    int4 = vals_total // 2 + scales_total
    print(f"file {raw.size} pos {pos} fixed {fixed} int8_values {vals_total} scales {scales_total}")
    print(f"entropy_per_head_values {math.ceil(h_group / 8)} +cdf -> kv {ent_group + scales_total} file {fixed + ent_group + scales_total} ({raw.size / (fixed + ent_group + scales_total):.3f}x)")
    print(f"entropy_per_channel_values {math.ceil(h_chan / 8)} +cdf -> kv {ent_chan + scales_total} file {fixed + ent_chan + scales_total} ({raw.size / (fixed + ent_chan + scales_total):.3f}x)")
    print(f"bits_per_value head {h_group / vals_total:.3f} channel {h_chan / vals_total:.3f}")
    print(f"int4_fixed kv {int4} file {fixed + int4} ({raw.size / (fixed + int4):.3f}x)")


if __name__ == "__main__":
    main()
