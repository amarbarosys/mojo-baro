# Report: gemma4 (Forge-1 E2B) packer and dense-engine wiring (lane-gemma4-port, 2026-11-16)

Skills loaded before the first edit: `model-bringup` (route `arch-port`, rules), `gguf-forensics`,
`gguf-tokenizer-spec`, `gpu-kernels` (rules, `inference-kernels`), `bench-gates`, `mojo-dev` (`mojo-syntax`,
`mojo-lean`, rules), `mojo-nightly-lane-builder`, `memory-optimization`, `lanes`, `mojo-baro`, `clean-room-build`.
Provenance of the architecture facts: `docs/provenance/gemma4.md`.

## M1 packer: PASS (`d24f685`)

`tools/gemma4-pack.mojo` writes `index.txt` (541 lines: name, dtype, file offset, bytes), `profile.txt` (one line per
layer: kind, head dim, own KV, KV source, pool slot, MLP width), `profile.mojo` (comptime shapes) and links
`pack.bin` to the GGUF. The weights are read in place: 0 bytes on disk instead of a 9.26 GB copy.

Commands and receipt (PACKDIR is the pack directory, the binary is `.work/gemma4-pack`):

```
.work/gemma4-pack /home/mario/Models/forge-1-gemma-4-e2b-f16/Forge-1-E2B-F16.gguf .work/gemma4/pack
tools/gemma4-pack-check.sh ~/Models/forge-1-gemma-4-e2b-f16/Forge-1-E2B-F16.gguf .work/gemma4/pack
```

PACKDIR = `/home/mario/Projects/mojo/mojo-baro-lanes/gemma4-port/.work/gemma4/pack`. Receipt (local, `exchange/` is
not tracked): `exchange/receipts/gemma4-port/pack-check.log`, also `.work/gemma4/pack-check.log`:

```
== arm: pack ==
entries 541 tensors 541 bytes 9257711756 problems 0
== reverse arm: one offset moved by 2 bytes must fail ==
FAIL blk.0.attn_q.weight: index (5584049730,6291456,f16) vs gguf-py (5584049728,6291456,f16)
entries 541 tensors 541 bytes 9257711756 problems 1
PASS gemma4-pack-check: every tensor accounted for, bytes equal, mutant caught
58.05 s 19302220 KB
```

The check uses gguf-py (llama.cpp's reader) as the oracle: count, total bytes, every entry's offset, size and
type, sha256 of the bytes, f16 -> f32 round trip, and `profile.txt` against the kv_source rule recomputed in
Python from the GGUF keys. Profile: 12 S slots (layers 0-3, 5-8, 10-13), 3 F slots (4, 9, 14); shared layers
15-34 read layer 13 (S, slot 11) or 14 (F, slot 2); MLP 6144 on 0-14, 12288 on 15-34.

## M2 forward, layer by layer: PASS (`6e884fb`)

`serve/gemma4.mojo` (engine), `kernels/gemma4_ops.mojo` (f16 GEMV with gelu epilogues, row RMSNorm with residual
and scale, NEOX rope with `rope_freqs`, embed, PLE input). The prompt runs as single decode steps (no batched
prefill yet). Reference: llama.cpp 956591f `llama-debug` with the `LLAMA_DUMP_DIR` patch
(`mojo-baro-archive/exchange/receipts/latent-wa/llama-debug-cpp-dump.patch`), built CPU-only in
`.work/gemma4/llama-dump` (the shared tree is untouched), f32 KV, `--tensor-filter '^l_out-[0-9]+$'`.

```
bench/gemma4-layers.sh ~/Models/forge-1-gemma-4-e2b-f16/Forge-1-E2B-F16.gguf .work/gemma4/pack bench/spark-prefill-prompts/p0768.txt .work/gemma4/m2-b
```

Receipt `exchange/receipts/gemma4-port/m2-layers.log` (746 ids, so the sliding layers see the window edge):

```
PASS gemma4-layers: gate layers 0 1 4 15 34 min cos 1.000000 1.000000 1.000000 1.000000 1.000000, bar 0.9999, below: []
```

Every layer passes 0.9999 except none; the lowest is layer 11 at position 567, 0.9999339. That position is
sensitive in llama.cpp too: its f16-KV run against its own f32-KV run reads 0.9998 there, and against the f16-KV
run we read 0.9995 (first M2 run, `.work/gemma4/m2-a`). The gate therefore uses the f32-KV reference, as
`bench/dense-run.sh` does. llama.cpp keeps only the last row on layers 15 to 34 (it prunes rows before the first
shared-KV layer), so those layers compare one position.

Numbers from the gate job: weights 9.26 GB read from the GGUF in 1.23 s; 746 single steps 5.86 s (7.85 ms per step).
