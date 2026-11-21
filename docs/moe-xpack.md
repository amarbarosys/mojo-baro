# experts.bin: the expert-major pack (BAROXP01)

Status: format v1, lane moe-paging (2026-11-21). Code: `serve/xpack.mojo` (reader, checksum), `tools/moe-xpack.mojo`
(info, build, verify). The idea of an expert-major, page-aligned expert store comes from the Betelgeuse README; the
layout and the code are ours (clean-room).

## Why

A GGUF stores the routed experts of a layer as three stacked tensors (`blk.L.ffn_gate_exps.weight`, `..up..`,
`..down..`). One expert is then three regions that are megabytes apart, at offsets that are not page aligned. A pager
needs one expert in one aligned read. `experts.bin` holds one record per (layer, expert).

## Layout (little endian, align 4096)

| offset | bytes | field |
|---|---|---|
| 0 | 8 | magic `BAROXP01` |
| 8 | 4 | version = 1 |
| 12 | 4 | header_bytes (multiple of 4096; the first record starts here) |
| 16 | 4 | align = 4096 |
| 20 | 4 | n_layers |
| 24 | 4 | n_experts per layer |
| 28 | 4 | n_parts = 3 (gate, up, down) |
| 32 | 8 | file_bytes |
| 40 | 8 | table_hash = xp_hash of bytes [128, 128 + 64 n_layers + 8 n_layers n_experts) |
| 48 | 4 | layout = 0 (raw GGUF bytes) |
| 52 | 12 | zero |
| 64 | 32 | architecture (`general.architecture`), NUL padded |
| 96 | 32 | source file name, NUL padded |
| 128 | 64 n_layers | layer table |
| then | 8 n_layers n_experts | checksum table (u64 per record, layer-major) |
| then | | zero padding to header_bytes |

Layer table entry (64 bytes):

| offset | bytes | field |
|---|---|---|
| 0 | 8 | off: file offset of expert 0 of this layer (multiple of 4096; 0 when the layer has no routed experts) |
| 8 | 4 | stride: bytes per record (multiple of 4096; 0 when the layer has no routed experts) |
| 12 | 4 | flags = 0 |
| 16 | 12 | part_bytes[3]: gate, up, down |
| 28 | 12 | part_type[3]: ggml type ids |
| 40 | 4 | n_in (hidden size, the row length of gate and up) |
| 44 | 4 | n_ff (expert width, the row length of down) |
| 48 | 16 | zero |

Record of (layer L, expert e), at `off[L] + e * stride[L]`: the gate bytes, then the up bytes, then the down bytes of
expert e, each exactly as in the GGUF tensor (`tensor_bytes / n_experts` at `e * that`), then zeros up to the stride.

Checksum: `xp_hash` of the whole padded record. `h = 0xcbf29ce484222325; for each little-endian u64 word w:
h = (h XOR w) * 0x100000001b3 mod 2^64`. It is FNV-1a over 8-byte words (records are multiples of 8 bytes).

`layout` leaves room for other payloads under the same index (for example a repacked ARM layout): a reader refuses a
layout it does not know.

## Rules for readers

- Refuse a wrong magic, version, align, n_parts or layout, a table hash mismatch, and any offset or stride outside the
  file. A missing or short record is an error: an engine never computes with zero weights.
- Model identity: the per-layer part sizes and ggml types must equal the GGUF's (or the dense file's) expert tensor
  geometry; `moe-xpack verify OUT FIRST_SHARD` compares every byte once after a build.
- The dense tensors, the tokenizer and (for qwen4exp) the per-layer embedding table stay in the GGUF. v1 does not
  write a stripped dense GGUF: the GGUF keeps its expert tensors, `experts.bin` is a second copy of them.
- btrfs: build into a directory with `btrfs property set DIR compression none`. On compressed extents O_DIRECT falls
  back to buffered reads.

## Qwen3.8-Flash-Next UD-IQ1_M (qwen4exp), from `moe-xpack info`

48 layers x 512 experts, top-10 routed. 24 layers have records of 1,638,400 bytes (gate and up IQ1_M 358,400 each,
down IQ4_NL 921,600; no padding), 24 layers have a stride of 1,769,472 bytes for 1,766,400 payload bytes (gate and up
IQ2_XXS 422,400 each, down IQ4_NL 921,600; 3,072 bytes of padding). File: 41,876,131,840 bytes (39.0 GiB), header
200,704 bytes. One token with no resident expert reads 10 x (24 x 1,638,400 + 24 x 1,769,472) = 817.9 MB.
Build 66 s (602 MiB/s), verify against the GGUF bytes 43 s, both under a 10 GB memory cap (2026-11-21).
