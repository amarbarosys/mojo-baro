# Metis next run: power, FLOPs, quality (investigation 2026-11-20, after the 400M round)

Baselines measured today on the 400M recipe (72.6M params, 16,384 ids/update), LACT profile AI-2700 (sclk <= 2700,
290 W cap). Receipts: `.work/metis-opt/pw/` (power + profile, S2048), `.work/metis-opt/seq2/` (step time per S).

## Baselines
- Step: 145.8 ms/update at S2048 (300 updates, one process), 169.4 at S4096.
- Power (hwmon power1_average, 1 s): 278.3 W average, 301 W peak, sclk 2534 MHz, 49.8 C: the 290 W cap almost binds.
  Energy 40.5 J/update = 2.47 mJ/token; the 400M run = ~1.0 MJ (0.27 kWh) GPU board energy.
- FLOPs: 8.17 TFLOP/update (6N 7.14 + causal attention 1.03) = 56.0 TFLOPS (46% of ~123 bf16 WMMA peak).
- Kernel split (rocprofv3, 120 updates): GEMM 57.6 + weight-grad GEMM 29.4 ms (82 TFLOPS on 6N), flash 30.1 ms
  (~34 TFLOPS), norm/rope/QK-norm 16.3 ms (96 small launches), swiglu 4.9, AdamW 2.7, CE/head 2.3, other 2.4;
  busy 145.6 of 148.2 ms wall.
- Quality (gates, 400M round): ppl 20.5, LAMBADA ppl 17.45, ARC-E 0.322, tools 55/56; PIQA 0.547 and ARC-C 0.170 at
  chance.
- Ruled out today: document mask (wiki articles median ~4,100 ids, 15% of ids in articles < 4096: ~2-6% of attention);
  XS-S kernel levers in flash (causal tiles already skipped).

## Levers, ranked (each: cost, expected gain, falsifier)
| # | lever | goal | size | expected | falsifier / gate |
|---|---|---|---|---|---|
| P1 | power cap sweep 200/230/260/290 W, 300 updates each | power | XS (LACT profile, OS change: needs Mario's OK) | tokens/J +10-20% at ~230 W for <= 10% speed loss (D1: 290 -> 402 W bought only +3%) | tokens/J and ms/update per cap, same job, warm |
| F1 | flash fwd/dq/dkv at S2048: tile and wave tuning toward GEMM efficiency | FLOPs | M (AMD skill read, flash-gate, grad-gate) | 30 -> ~18 ms, -8% step | flash-gate PASS + STEADY A/B same job |
| F2 | fuse QK-norm + rope (+ rms where it feeds a GEMM) | FLOPs | S-M (grad-gate) | 16.3 -> ~10 ms, -4% step | grad-gate per tensor + STEADY A/B |
| Q1 | tokenizer tokv3, 8192 ids (`.work/tokv3`, `miniagi/latent/tokv3-train.sh`; replaces tokq2; report `docs/lanes/2026-11-20-tokv3-report.md`) | quality/speed | S (re-encode corpus on CPU; llama.cpp and spark parity gated, 7 of 7) | measured on held-out text: -2.3% tokens for the 6.5 GB corpus against tokq, +25% bytes per token on own text; 16384 ids cost +3.6% (tokens x step time) | same-recipe A/B in bits per byte (tokenizer-neutral) |
| Q1b | merges across spaces (`superbpe` pre-type) | quality/speed | M (trainer stage in bpeq, pre-type in gguf_qwen3) | -11.0% tokens at the same V and step time (HF oracle, 20 MB sample); quality at 73M unknown | bits per byte at equal GPU time against Q1 |
| Q2 | more tokens: 1.5B (~20/param), ~3.8 h at 146 ms/update in LOOP chunks | quality | XS (run time) | LAMBADA / ppl keep falling (loss still -0.014 bpb per chunk before the cooldown) | same gates as the 400M round |
| Q3 | data for common sense (PIQA, ARC at chance): educational text or synthetic explainers from a local 27B | quality | M-L | PIQA / ARC-C above the untrained control | baro-bench vs the 400M model |
| Q4 | lr at the long horizon: 3e-4 vs 6e-4, 2 seeds, 1,780-update WSD runs | quality | XS (4 x 4.5 GPU-min) | unknown (3e-4 won only at 600 updates) | bpb, 2 seeds |

Compute-optimal size check: a ~4 h budget is ~7e17 FLOP; N_opt = sqrt(C / 120) ~ 76M, so 73M is right-sized for that
budget. A wider model (lesson 22: D2048 L3 at 70.7 vs 62.5 TFLOPS) pays only with a larger token budget.

## Q4 frozen before the run (2026-11-20)
Arms: lr 3e-4 vs 6e-4, seeds 1 and 2, 1,780 updates each (full WSD: warmup 30, cool 0.2), S2048 b8, corpus .work/m400.u16,
binary q2048r, LACT Training-Metis. Read: trainer test_bpb per run. Rule: a winner needs |mean diff| > 2x the larger
same-lr seed spread; otherwise 3e-4 stays. No direction predicted (3e-4 won at 600 updates S512; 6e-4 was ~0.12 worse there).

Q4 result (.work/metis-opt/lr, Training-Metis): 3e-4 seeds 1.6788 / 1.6608 (mean 1.6698), 6e-4 1.7316 / 1.6799 (mean
1.7057); diff 0.036 < 2 x 0.052 = 0.104: no winner by the frozen rule, **3e-4 stays** (6e-4 is less stable across seeds).
Step times in this job (165-174 ms) were slowed by a concurrent CPU run on the host; bpb unaffected.

## Q1 short A/B frozen before the run (2026-11-20): tokv3 vs tokq at equal GPU time
Text: m400 ids [0, 60M) + the proto2 mix (last 71.5M ids) decoded with tokq = 418,939,626 B (.work/tokab/text.txt),
re-encoded: tokq 131,530,925 ids (3.185 B/id), tokv3 (lane-tokv3, sha 617993800f0bf982) 122,411,247 ids (3.422 B/id, -6.9%).
Arms: from zero, 1,780 updates S2048 b8 (same tokens/update, same V 8192, same step time), lr 3e-4 WSD, seeds 1 and 2,
q2048r, Training-Metis. Score: trainer test_bpb (bits per byte of the held-out last 0.5% of each corpus: the same text
region, cut at slightly different byte offsets). Rule: tokv3 wins if mean bpb lower by > 2x the larger seed spread;
otherwise "no measurable gain at this length". Prediction: tokv3 lower (it reads ~7% more text in the same updates).
Result (.work/tokab/results.txt): tokq 1.5545 / 1.5529 (mean 1.5537), tokv3 1.5577 / 1.5764 (mean 1.5670). tokv3 is 0.013
higher (worse), inside 2 x 0.0187: **no measurable gain at this length; prediction MISSED** (direction wrong on both
seeds). STEADY 156 vs 161 ms (same V; not explained). A fresh embedding for 7,911 new tokens may need more than 29M
tokens; the decisive arm is longer (the 400M budget).

## Order
P1 (needs the OK) and Q4 in one short GPU session; F1 + F2 as one kernel round; Q1 before the long run; Q2 is the run.
Q3 needs a data plan of its own.
