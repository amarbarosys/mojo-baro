# xfuse smoke: predictions, frozen by commit before the first GPU run

Spec: `docs/design/xfuse.md` section 6.9 (commit `e607b7b`). Lane t5, 2026-12-02. This file is committed before any
smoke receipt exists (`git log --oneline -- bench/xfuse/x5-protocol.md miniagi/xfuse/PREDICTIONS-smoke.md` shows
both ahead of `exchange/receipts/xfuse/t5/smoke.txt`). A miss is reported as measured, never re-cut.

What the smoke may claim: it proves the TRAINER (the backward is right, the loop is deterministic and resumable, the
data path reaches the loss). It does not prove the bridge: 300 steps on 64 items is far under the budget of a real
run (C2C: loss flat at about 250 steps of macro batch 256). No smoke number goes into the X5 gate.

## Setup the predictions refer to

- Data: 80 GSM8K train items from `~/Models/datasets/gsm8k/main/train.jsonl`, text = the worked answer (the part before
  `####`, calculator spans dropped, as `tools/latent-data.mojo` does); member rows = Llama-3.1-8B-Instruct Q4_K_M layer
  30 from `hidden-probe-dump` (llama.cpp CPU, `src=llamacpp`); speaker tokens = Ornith-1.5-9B tokenizer; 64 train items
  and 16 val items, split by item, never by row.
- Trainer: `xfuse train` defaults of spec 6.8 (b 512, lr 3e-4, warmup 30, wd 0.01, clip 1, r 1024, ginit 1.0, lam 1.0,
  tau 0.05, seed 1), `steps=300`, `every=25`, `ckpt=100`.
- Arms of the smoke: `matched` (shuffle=0), `shuffled` (shuffle=1), a same-seed rerun of `matched`, and a resume of
  `matched` from step 100.

## Predictions (spec 6.9, copied, with the numbers they are judged by)

**(a) matched run.** Val CE at step 300 is at least 1.0 nat under val CE at step 0, AND val top-1 at step 300 is above
the share of the most frequent target token among the val rows (computed from `tgt.i32` of the val items and printed
in the receipt before the run).

**(b) `shuffle=1` run.** Val CE at step 300 of the shuffled-sender run is at least 1.0 nat above the matched run's val
CE at step 300 (same seed, same steps, same val rows; only the train rows' sender is swapped).

**(c) identity.** (i) A same-seed rerun of the matched run gives a byte-identical `step-300.xbr` (sha256 equal).
(ii) A run resumed from `step-100.opt` and `step-100.xbr` to step 300 gives a byte-identical `step-300.xbr` to the
uninterrupted run. (iii) `xfuse gate0`: with g = 0 the bridge output equals the linear path byte for byte.

**(d) oracle bar.** `xfuse check` against `tools/xfuse_oracle.py` on the tiny config in f32: every tensor
(`gm wp w1 w3 w2 g`, and the loss) at relative L2 of at most 1e-4.

## Extra predictions (added by the builder, same commit, judged the same way)

- (e) Step-0 val CE lies between 11.5 and 14.0 nat. Reason: at init `yh` is close to uncorrelated with every row of
  `Eh` (cosine near 0, so `z` is near 0 and CE is near ln 248320 = 12.42). A step-0 value outside the range means the
  loss, `Eh` or the tau scaling is wrong, and the other predictions are then not read.
- (f) Train CE at step 300 of the matched run is at least 3.0 nat under its step-0 value (64 items give about 8000 rows
  for 29.4 M parameters: the map can memorise). A matched train CE that does not fall by 3 nat with val falling by
  1 nat would say the model is data-starved, not broken.
- (g) `sep` (val CE with the next item's rows minus matched) at step 300 is above 0.5 nat for the matched run and
  within 0.5 nat of 0 for the shuffled run. Reason: a shuffled sender has no content to separate.
- (h) Peak VRAM of one training process stays under 8 GB (the embedding table is 2 GB in bf16; `gpu-wait --vram 8`).
  Free VRAM and `gpu-wait list` are printed before and after.

## Reading order of the result

(e) first: a miss there stops the reading. Then (d) and (c), the trainer's correctness. Then (a), (b), (f), (g), the
smoke's learning claims. Every line of the receipt carries met or missed with its numbers.
