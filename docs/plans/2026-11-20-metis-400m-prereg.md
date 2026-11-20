# Metis 400M-token round (prereg, frozen before any run)

Date 2026-11-20. Frozen by the commit that adds this file. Predictions, not adoption bars (no minimum-gain rule).
Why: proto2 (docs/plans/2026-11-19-metis-proto2-prereg.md, results 5da2ae0) saw 39M tokens for 73M parameters
(0.5 tokens/param); tool use was learned (22/56) but LAMBADA ppl fell 45.5 -> 80.2. This round scales tokens 10x.

## Arm
- metis-63m-400m: same shape and recipe as proto2 (D1024 H16 L5 FF2816 V8192, AdamW lr 3e-4, warmup 30, WSD cool 0.2,
  zinit, QK-norm), binary `.work/latent63m/q4096r`, S=4096 b=4 (16,384 ids/update), **24,400 updates = 399.8M ids**.
- Corpus `miniagi/latent/metis-mix400.sh`: wiki6g ids [100M, 430M) (330M) + proto2 mix (71.5M) = 401.5M ids; the
  trainer samples random windows, so shares = 82% wiki, 18% proto2 mix (tools rows 2% of ids, was 12%).
- Chunks: `CHUNK=1780 miniagi/latent/metis-train.sh .work/m400 .work/m400.u16 24400` (~5 min each, 14 chunks),
  byte-identical resume (resume-gate). Cooldown starts at update 19,520 (chunk 11).
- Speed receipt before the run (2026-11-20, rocprofv3 `.work/metis-opt/`): STEADY 169.4 ms/update warm (191.4 cold
  clock); kernel split per training update: GEMM ~50%, flash attention ~57 ms (fwd 15, dkv 26, dq 15), host wait 0.
  No XS-S speed lever found: flash already skips masked causal tiles; a document mask would buy ~10% (only 30% of the
  proto2 mix is in documents < 4096 ids; wiki6g has no separators), M size, not this round.

## Predictions (read at the end, update 24,400)
1. llama-perplexity on `.work/proto2-gate/tail.txt` (held-out in both runs), c 4096: <= 50 (proto2 72.0).
2. baro-bench: LAMBADA ppl <= 40 (proto 45.5, proto2 80.2); ARC-E >= 0.31 (proto2 0.280); PIQA >= 0.57 (0.550).
3. metis-toolgate (30/20/10, held-out subjects): total used >= 15 of 56 (proto2 22; tool rows diluted 6x).
4. Trainer test_bpb (own held-out last 1%, wiki-free: the proto2-mix tail) < 1.664 (proto2).
Per chunk: train loss and the checkpoint step only (no bars; lr is flat until update 19,520).

## Amendment 1 (2026-11-20, after chunk 1, before chunk 2; Mario's pick)
- Sequence-length warmup: updates 1,780-19,520 (stable lr phase) at S=2048 b=8 (`.work/latent63m/q2048r`, same -D line,
  LAT_S=2048), updates 19,520-24,400 (cooldown) at S=4096 b=4. Tokens per update unchanged (16,384); the chunk ending at
  19,520 is shortened to land on the boundary.
- One save per chunk (SAVE = CHUNK): a save costs ~1.9 s (save=10 run 361 vs 168 ms/update).
- Step time, one warm job (.work/metis-opt/seq2): S4096 169.4 ms (3 runs 167.7 / 166.9 / 171.9), S2048 142.2, S512 123.5.
- Predictions unchanged. Risk named: 4096-context use is learned in the last 4,880 updates (80M tokens) only.

## Results
| chunk | updates | STEADY ms/update | test_bpb (lr flat, no cooldown) | closure_bpb | receipt |
|---|---|---|---|---|---|
| 1 | 0-1780 | 178.2 | 1.8475 | 2.0459 | .work/m400/train.log, .work/m400-chunk1.log |
| 2 (S2048) | 1780-3560 | 144.0 | 1.6218 (eval at S2048: not comparable with chunk 1) | 1.4130 | .work/m400-chunk2.log |
| 3 (S2048) | 3560-5340 | 141.2 | 1.5475 | | .work/m400-chunk3-6.log (LOOP=4, one job) |
| 4 (S2048) | 5340-7120 | 141.9 | 1.5097 | | same |
| 5 (S2048) | 7120-8900 | 143.6 | 1.4723 | | same |
| 6 (S2048) | 8900-10680 | 143.8 | 1.4464 | 1.2451 | same |
| 7 (S2048) | 10680-12460 | 144.8 | 1.4246 | | .work/m400-chunk7-10.log (LOOP=4) |
| 8 (S2048) | 12460-14240 | 143.4 | 1.4076 | | same |
| 9 (S2048) | 14240-16020 | 147.8 | 1.3967 | | same |
| 10 (S2048) | 16020-17800 | 141.7 | 1.3831 | 1.1790 | same |

Chunks 3-6 in one gpu-wait job: wall 1062 s for 1015.9 s of training (overhead 11.5 s per chunk: init, corpus load,
eval, save). Chunk 2 alone: 357 s wall for 256 s of training (90 s queue wait behind another session's job).

### Chunks 11-14 and final gates
| chunk | updates | STEADY ms/update | test_bpb |
|---|---|---|---|
| 11 (S2048) | 17800-19520 | 146.0 | 1.3753 |
| 12 (S4096, cooldown) | 19520-21300 | 172.3 | 1.3373 |
| 13 (S4096) | 21300-23080 | 170.9 | 1.3076 |
| 14 (S4096) | 23080-24400 | 170.9 | 1.2939 |

Final gates (`.work/m400-gate/gates.sh`, GGUF `.work/m400-gate/metis-63m-400m.gguf`; real model, real tools):

| prediction | proto2 | measured | verdict |
|---|---|---|---|
| 1. llama-perplexity proto2 tail, c 4096 <= 50 | 72.02 | 20.48 +- 0.14 | MET |
| 2a. LAMBADA ppl <= 40 | 80.2 | 17.45 (acc 0.099, proto2 0.026) | MET |
| 2b. ARC-E >= 0.31 | 0.280 | 0.322 | MET |
| 2c. PIQA >= 0.57 | 0.550 | 0.547 | MISSED |
| 3. toolgate used >= 15 of 56 | 22 | 55 (brain 20/20, js 29/30, web 6/6) | MET |
| 4. test_bpb < 1.664 | 1.664 | 1.294 | MET |
Template parity PASS 2/2. ARC-C 0.170 (control 0.240, proto2 0.201): below chance, not a prediction; read as noise at this
size. Toolgate "used" = the answer shares a word with the real tool result: a weak check of answer quality.
Untrained control in the same job: ARC-E 0.252, PIQA 0.518, LAMBADA ppl 10057.
