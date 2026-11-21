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

Gates: toolgate on the XTX (standard harness, F32, `metis-toolgate.sh ... 30 20 10 0`, 56 rows), runaway = max calls in
one message over the 56 (`max_per_msg`), test_bpb on the step 3 test windows (start 1.3254 by the Mojo trainer).

| measure | bar | reading |
|---|---|---|
| toolgate used, median of 3 seeds | >= 50/56 for every arm (no loss against the start) | |
| runaway max_per_msg, K2 | <= 2 on all 3 seeds | start 223 |
| K2 runaway vs K1 | lower on every seed | the spelling, not the rehearsal |
| test_bpb rise vs 1.3254 | <= 0.5% | |

## Results
(filled after runs)
