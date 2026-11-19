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
(empty until the runs)
