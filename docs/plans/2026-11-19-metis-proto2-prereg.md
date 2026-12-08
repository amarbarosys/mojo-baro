# Metis prototype 2: compact template + real tool rows (prereg, frozen before any run)

Date 2026-11-19. Frozen by the commit that adds this file; numbers against it go in the Results section below and in
`~/Brain/mojo/mojo-baro/` the same turn. Predictions, not adoption bars (no minimum-gain rule, 2026-10-09).

## Arms
- **A (control):** `.work/proto/metis-63m-proto.gguf` (2400 updates S512 b32, old verbose system turn, calc only),
  served with `TEMPLATE=miniagi/latent/metis.jinja CTX=4096` and the four tools declared. This is a prompt-only
  control: it sees the same Tools line and no training row for brain_ask, web_fetch or run_js.
- **B:** metis-63m-proto2: same recipe (AdamW lr 3e-4, warmup 30, cool 0.2, zinit, QK-norm), `.work/latent63m/q4096`,
  S=4096 b=4 (16,384 ids per update, as A), 2400 updates, corpus from `metis-mix.sh`: compact system turn everywhere,
  MetaMath 40 MB + GSM8K-tool + toolgen train rows x4 + the first prototype's wiki, Brain and transcript parts.
  Export with `gguf_qwen3_4096 ... miniagi/latent/metis.jinja`.

## Gates and predictions
1. Template parity first: `metis-template-gate.sh` PASS on B's GGUF (embedded template, no file).
2. Tool use, `metis-toolgate.sh MODEL .work/tooldata OUT 30 20 10` (held-out subjects, real tools, greedy, CPU):

   | | A predicted | B predicted |
   |---|---|---|
   | run_js called / valid / used of 30 | <= 2 / <= 1 / <= 1 | >= 15 / >= 10 / >= 8 |
   | brain_ask called / used of 20 | <= 2 / <= 1 | >= 10 / >= 6 |
   | web_fetch called / used of 10 | <= 1 / <= 1 | >= 5 / >= 3 |
   | total used of 60 | <= 3 | >= 17 |

   Main risk: 73M parameters, about 1,500 distinct tool rows seen about 3 times each, and long JS code strings.
3. baro-bench (S=4096 benchprep, BIN q4096): B within the 600-update noise of A on ARC-E (A 0.297) and PIQA (A 0.549);
   LAMBADA ppl B <= 55 (A 45.5: same text share, but 8x longer sequences give fewer documents per update).
   GSM8K tool EM: B >= A (0.0).
4. Harness: one real `metis-chat.sh B --ask` per tool prints the call and the final answer (stderr receipt saved).

## Results
Receipts: mojo-baro `.work/proto2-gate/` (gates.log, A/summary.txt, B/summary.txt, bench.log, ppl.log), run 2026-11-19
17:43 to 18:30. Trainer: 2400 updates, 405 s, 168.3 ms/update, test_bpb 1.664, corpus 71,530,925 B. Real model, real tools.

1. Template parity: PASS 2/2 rows on B's GGUF.
2. Tool use (held-out subjects; web had 6 held-out rows, not 10: deviation, bars read as written):

   | | A measured | A predicted | B measured | B predicted |
   |---|---|---|---|---|
   | run_js called / valid / used of 30 | 0 / 0 / 0 | <= 2 / <= 1 / <= 1 | 30 / 22 / 10 | >= 15 / >= 10 / >= 8 |
   | brain_ask called / used of 20 | 0 / 0 | <= 2 / <= 1 | 17 / 10 | >= 10 / >= 6 |
   | web_fetch called / used of 6 | 0 / 0 | <= 1 / <= 1 | 3 / 2 | >= 5 / >= 3 (MISSED) |
   | total used | 0 of 56 | <= 3 | 22 of 56 | >= 17 |

3. baro-bench (untrained control in the same job: ARC-E 0.252, PIQA 0.518, LAMBADA ppl 10057):
   B ARC-E 0.280 (A 0.297, -0.017), ARC-C 0.201, PIQA 0.550 (A 0.549), LAMBADA acc 0.026, ppl 80.2 (bar <= 55: MISSED).
   GSM8K tool EM: NOT RUN (gen job cancelled at 280 of 1319). llama-perplexity on the mix tail: 72.02 +- 0.54.
4. Harness: one calc call only (`[calc] {"expr":"72/72"} -> 1`, chat-q8.err); brain_ask and web_fetch asks NOT RUN.

Verdict: tool use learned (22 of 56 vs 0, 4 of 5 tool predictions met); general text quality fell (LAMBADA ppl 45.5 -> 80.2,
ARC-E -0.017). 39M training tokens for 73M parameters (0.5 tokens per parameter) is the limiter named for the next round.
