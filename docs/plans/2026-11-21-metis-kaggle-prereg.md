# Prereg: Metis on Kaggle (lane metis-kaggle), 2026-11-21

Brief: `.work/briefs/2026-11-21-metis-kaggle.md`. Kaggle arms are their own arm family, never mixed into the sleep-round
bars (`2026-11-21-metis-sleep-prereg.md`). Private Kaggle resources only (dataset `amarbaro/metis-kaggle-in`).

## Start model
`.work/mx/gate/metis-73m-x4096.gguf` (F32, 72.6M, x4096 round, 20,595 updates). Local receipts: llama-perplexity ROCm
on `.work/proto2-gate/tail.txt` c 4096 PPL 28.1741; c 512 x 32 chunks PPL 28.8954 with `--kl-divergence-base`
(`kld512.base`, 8,160 scored positions, uint16 log-probs, resolution about 2.4e-4 nats).

## Step 1 pilot (one T4 session)
- (b) Mojo 1.2.0 (the local toolchain) from pip, a vector-add GPU kernel built and run on the T4: PASS = prints VADD OK.
  Same for `kernels/test_arch_dot.mojo` (the arch seam's NVIDIA dp4a branch).
- (c) llama.cpp at the local commit 3057bb66c, CUDA sm_75. Gate is backend parity against the ROCm base file, bars in
  step 2. Deviation from the brief: toolgate needs the local tool executors (brain_ask reads ~/Brain, run_js is the local
  hub), so toolgate of every Kaggle-trained checkpoint runs on the XTX through the standard harness; Kaggle carries the
  CUDA parity gate instead.

## Step 2 parity bars (frozen before the first Kaggle run of step 2)
Scored on the 8,160 positions of `kld512.base`. Diff = |logprob_arm - logprob_base| over vocab entries the base stores
above its clip (base q > 0, within 16 nats of the max).

| arm | max abs logprob diff | mean KLD (nats) | top-1 agreement (teacher-forced) |
|---|---|---|---|
| llama.cpp CUDA F32, T4 | <= 0.02 | <= 1e-4 | >= 99.5% |
| PyTorch F32 (our gguf -> safetensors converter, HF Qwen3), T4 | <= 0.02 | <= 1e-4 | >= 99.5% |
| PyTorch fp16 autocast, T4 | reported | <= 2e-3 | >= 98.5% |

Top-1 agreement over all 8,160 forced positions is the teacher-forced form of greedy agreement (CLAUDE.md: identity gates
are teacher-forced, never free greedy past a few hundred ids). A missed bar stays missed.

## Step 3 training parity (frozen before the first run of either side)
Same start (`.work/mx/run/m/params.f32`, exported F32 to the start gguf), same data: `exchange/receipts/metis-kaggle/windows.py`
replays run.mojo's xorshift streams (train dseed 30001 over ids [0, nc - nc/100), test 20001 over the last 0.5%) and
writes the exact windows, so PyTorch reads the batches the Mojo trainer draws. 200 updates, S 2048, b 8 (16,384 ids),
AdamW 0.9/0.999 eps 1e-8, wd 0.01 on every tensor (decoupled, as adamw_k), clip 1.0, lr 3e-4, warmup 30 (t = it + 1),
WSD cool 0.2, seed 1. Mojo arm: `q2048k1` (bf16 WMMA GEMMs, fp32 master) on the XTX. Torch arms on the T4: f32, and
fp16 autocast with a grad scaler.

| measure | bar (torch f32 vs Mojo) | torch fp16 |
|---|---|---|
| loss at it 0 (start params, batch 0): the data-replay receipt | abs diff <= 0.01 | <= 0.02 |
| start test_bpb (Mojo: N 1, lr 0) | abs diff <= 0.002 | <= 0.004 |
| logged batch loss, it 0, 20, ..., 180, 199 | max abs diff <= 0.05 | <= 0.08 |
| test_bpb after 200 updates | rel diff <= 0.5% | <= 0.5% |

## Step 4 methods (frozen before the first method run)
Every arm: start params, 600 updates, S 2048, b 8, lr 1e-4 constant then cool 0.2, AdamW as step 3, torch fp16 on a T4,
seeds 1 2 3 (one arm-seed per GPU of the T4 x2). Windows from `mx.u16`; the proto2 mix (tool and chat text) is its last
54,220,103 ids, and no window reaches the last 1% (the test split is in the last 0.5%).
- K0 continued pretraining: 8 of 8 windows anywhere in [0, nc - nc/100).
- K1 tool rehearsal: 5 windows anywhere, 3 from the mix region.
- K2 lone-quote close spelling: K1, and in the 3 mix windows half of `"}}\n` (id 2166) are spelled `"` `}}` `\n`
  (34 2654 10) and half of `"}` (2004) `"` `}` (34 125). Surgery report (mojo-neuron aa462a9): row 42 emits a lone `"`
  that no training row ever closes.
- K3 filtered self-episodes (sleep A1 analogue): only if the sleep lane's wake set lands this session; else NOT RUN.
- K4 app tool set (amendment 1, before any method run; boss DO 2026-11-21): the sleep lane's `.work/sleep/approws/app.u16`
  (6c30d63 apptoolgen.sh, 3,000 rows, 1,220,131 ids, sha256 332176b57fc49910; web_fetch family held out, the 8 sweep
  questions never verbatim) mixed as sleep A3 does: emixall 0.3, floor(2.4 (it + 1)) - floor(2.4 it) of the 8 sequences
  per update are app windows, the rest rehearsal. Compared against sleep A3 (same rows, dense, XTX). Extra gate: host
  app check `metis-appcheck.sh` TOOLSET=app (8 sweep questions, web_fetch held out), start model 0/8 final.

Amendment 2 (before any method GPU run; training protocol "matched is not tuned"): each arm picks its lr on seed 1 from
{3e-5, 1e-4, 3e-4} by val_bpb on 64 windows of the trainer's validation split (ids [nc - nc/100, nc - nc/200), never the
test split, never a gate), then seeds 2 and 3 run at that lr. Budget: 72.6M params, 600 x 16,384 = 9.8M ids per run
(0.14 ids/param, a fine-tune), about 10 P100-min per run, 4 arms x (3 + 2) = 20 runs, about 3.3 P100-hours.

Amendment 3 (before any method GPU run; partner reviews codex + agy, `.work/kaggle/review-step4.md.{codex,agy}.md`):
- lr pick: general val_bpb picks retention, not the tool skill K1/K2/K4 aim at. Two dev slices are cut out of training for
  every arm: mix-dev = the last 1,000,000 ids of the mix region before the validation split, app-dev = the last 10% of
  `app.u16` rows (so K4 trains on 90% of A3's rows; reported against A3). K0 picks by val_bpb; K1/K2 by mix-dev CE, K4 by
  app-dev CE, each among lrs whose val_bpb rises <= 0.5% over the start's, else by val_bpb. Dev slices are not
  family-disjoint from training (the toolgate's held-out families stay out of all training data).
- K1 and K2 draw the same window offsets; K2's spelling draws use their own stream. A rewrite lengthens the window, so
  K2's tokens after the first rewrite are shifted against K1's (inherent to the change, reported).
- K2 runaway bar: lower than K1 on every seed, or both at the floor (1 call per message).
- Runner fails closed: aborts on the first failed child, needs all 20 finite results; every exported gguf is reloaded and
  its logits match the trained model (max abs <= 1e-4) or the run fails.

Amendment 4 (before any method run; boss ACK 2026-11-21 18:5x): Kaggle P100/L4/T4 stayed QUEUED for 30-85 min, so the
step 4 arms run on the **XTX with the Mojo trainer** (`.work/sleep/bin/q2048s`, the sleep lane's build with ecorp /
emixall; same math as the step 3 q2048k1, parity proven there). Results carry `card=XTX`. Jobs <= 300 s, normal priority,
interleaved with the sleep lane. What changes against amendments 2-3:
- Data as trainer files (`.work/kaggle/xtx/`, built by `mkdata.py`, sha256 in the report): `mix-train.u16` = corpus ids
  [mix start, nc - nc/100 - 1,000,000); `mix-split.u16` = the same with the K2 spelling (half of 2166 / 2004, one fixed
  draw, seed 0, for all seeds); `app-train.u16` = the first 90% of `app.u16`. K1 / K2: ecorp = mix-train / mix-split,
  emix 0.375 emixall=1 (3 of 8 per update); K4: ecorp = app-train, emix 0.3 emixall=1 (as A3). K0: no ecorp.
- The rehearsal windows come from the trainer's own [0, nc - nc/100) and can touch mix-dev (1M of 333M ids, about 14 of
  4,800 windows per run); reported, not removed.
- lr pick evals (lr 0, one update, the RESULT line): dev and val slices are each written 200 times into an eval file, so
  the trainer's last-0.5% test windows fall inside exactly one copy of the slice (`mixdev-eval`, `appdev-eval`,
  `val-eval`, 200,000 ids each, app-dev = its 10%). test_bpb is still the real RESULT line of the training run.

Amendment 5 (before any method run; START receipt `.work/kaggle/xtx/runs/START-s1-lr0/result.txt`): the start model
scores mix-dev [nc - nc/100 - 1e6, nc - nc/100) at 0.459 bpb against 1.639 on the validation slice, because the x4096
pretraining covered [0, nc - nc/100): mix-dev is not held out. Mix-dev moves into the never-trained validation split:
ids [nc - nc/100 + 200,000, + 400,000) (the proto2 tool/chat tail, right after the val slice). The training windows
and files of amendment 4 stay as they are (mix-train still ends 1e6 before the split; that gap is now unused).

Gates: toolgate on the XTX (standard harness, F32, `metis-toolgate.sh ... 30 20 10 0`, 56 rows), runaway = max calls in
one message over the 56 (`max_per_msg`), test_bpb on the step 3 test windows (start 1.3254 by the Mojo trainer).

| measure | bar | reading |
|---|---|---|
| toolgate used, median of 3 seeds | >= 50/56 for every arm (no loss against the start) | |
| runaway max_per_msg, K2 | <= 2 on all 3 seeds | start 223 |
| K2 runaway vs K1 | lower on every seed | the spelling, not the rehearsal |
| test_bpb rise vs 1.3254 | <= 0.5% | |

## Results
**RETRACTED 2026-11-21: the card was not a P100.** kaggle-cli marks `NvidiaTeslaP100` retired: "Sessions run on the
default GPU (NvidiaTeslaT4) instead" (src/kaggle/api/kaggle_api_extended.py `_RETIRED_ACCELERATORS`); CLI 2.2.4 printed
no warning and the server stores `machine_shape: Gpu`. Steps 2-3 ran on the default single **T4**, the card the bars
name. Device name not printed by the scripts (UNVERIFIED by name; fp16 3.1x faster than f32 fits T4 tensor cores, not a
P100). The `NvidiaTeslaT4` shape (T4 x2) is what queued 55-85 min; the default GPU started in 20 s.

### Step 2 parity (8,160 positions vs ROCm `kld512.base`)
| arm | max abs logprob | mean KLD | top-1 | verdict |
|---|---|---|---|---|
| PyTorch F32, CPU (Kaggle) | 0.0116 | -4.0e-7 | 99.95% | PASS |
| PyTorch F32, CUDA (T4, default GPU) | 0.0116 | 3.1e-7 | 99.95% | PASS |
| PyTorch fp16 autocast (T4, default GPU) | 0.0233 (reported) | 2.2e-6 | 99.79% | PASS |
| llama.cpp CUDA (T4) | | | | NOT RUN (T4 queue) |
Converter: 57 tensors, tied embedding, none missing or unexpected. Negative KLD: below the base's uint16 resolution.

### Step 3 training parity (Mojo q2048k1 on the XTX vs PyTorch on the Kaggle default T4)
| measure | Mojo | torch f32 | torch fp16 | bar | verdict |
|---|---|---|---|---|---|
| loss at it 0 | 3.053962 | 3.054045 (diff 8.3e-5) | 3.054034 (7.2e-5) | 0.01 / 0.02 | PASS |
| start test_bpb | 1.325426 | 1.325421 (6e-6) | same | 0.002 / 0.004 | PASS |
| logged loss, 11 points, max abs diff | | 0.00148 | 0.00147 | 0.05 / 0.08 | PASS |
| test_bpb after 200 updates | 1.353147 | 1.352435 (-0.053%) | 1.352434 (-0.053%) | 0.5% | PASS |
| time per update | 143.7 ms (XTX) | 3.08 s (T4) | 0.98 s (T4) | | |
The data replay (windows.py) is exact: it-0 loss matches to 8e-5 on the same batch. The XTX trainer is 6.8x faster than
the T4 fp16 twin per update. GPU used: 16 min (Kaggle default GPU).
