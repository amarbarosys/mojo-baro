# Tokenizer v3: vocabulary size, frozen before the step-time probe (2026-11-20)

Lane `lane-tokv3`. Question: which vocabulary size V gives the lowest end-to-end training cost for Metis (D1024 L5 FF2816,
tied embedding) on the same text. Brief: `.work/briefs/tokenizer-v3-brief.md` question 1.

## Measured before the probe (CPU, `miniagi/latent/tokv3-sweep.sh`, candidate `w70-600`)

Tokens for the reference corpus (every source once, 6.52 GB, wiki 92% of bytes; bytes per token from the held-out tails):

| V | tokens | vs 8192 |
|---|---|---|
| 8192 | 1892.9M | 1.000 |
| 12288 | 1796.0M | 0.949 |
| 16384 | 1739.3M | 0.919 |
| 24576 | 1673.6M | 0.884 |

## Arms

`run.mojo` builds, same `-D` line as `q2048r` / `q4096r` except `LAT_V` (8192, 12288, 16384, 24576) and `LAT_S` (2048, 4096).
Each arm: `toks 60 B 1` with `B = 16384 / S` (16,384 ids per update), `lr=3e-4 warmup=30 cool=0.2 zinit=1 warm=20`: STEADY over
updates 21 to 60. Corpus per arm: the same 30 MB of text encoded with the candidate tokenizer of that V. One gpu-wait job,
LACT profile Training-Metis (not changed). Order: S2048 V up, S4096 V up, S2048 V down (the third pass gives a same-arm
repeat for the spread). Read back per arm: the `params` line of the log (V, np) and the vocab line.

## Predictions

Step time relative to V 8192 at the same S (head GEMM, CE and embedding backward grow with V; the rest does not):

| V | S2048 | S4096 |
|---|---|---|
| 12288 | 1.04 to 1.07 | 1.03 to 1.06 |
| 16384 | 1.08 to 1.13 | 1.06 to 1.11 |
| 24576 | 1.17 to 1.26 | 1.13 to 1.22 |

Same-arm repeat spread (S2048 pass 1 vs pass 3): under 1.5%.

## Decision rule

`cost(V) = tokens(V) x ms_per_update(V, S2048)` (the flat-lr phase is S2048; S4096 is reported beside it). The V with the
lowest cost wins. When two sizes are inside the measured repeat spread, the smaller V wins (fewer parameters, more updates
per token row at 1.5B tokens). No minimum-gain bar. The step-time probe decides cost only: no quality claim follows from it;
rare-token coverage per V is reported from counts on the encoded sample.
