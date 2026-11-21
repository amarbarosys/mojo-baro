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
Same start (`.work/mx/run/m/params.f32`, exported F32 to the start gguf), same data: `.work/kaggle/parity/windows.py`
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

## Results
(filled after runs)
