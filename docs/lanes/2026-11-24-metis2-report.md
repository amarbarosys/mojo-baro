# Metis 2 night report (2026-11-24)

Live journal: https://claude.ai/artifact/KMjqSVDu4kk4Xaw7mWdKPv (art.amarbaro.com publish blocked: prod-art token
missing in the container). Rules and todo: `docs/plans/2026-11-24-metis2-night-todo.md`. Prereg:
`docs/plans/2026-11-24-metis2-prereg.md`. All numbers are real runs unless marked.

## What Metis 2 is
- Shape **W3**: d2048, 3 layers, 32 heads of 64, FF 5632, V 12288: 175.2M parameters (2.4x the champion's 72.6M).
  Picked over depth L10 (d1024, 10 layers, 141.1M) by the frozen chunk-1 rule: held-out bpb 2.725 vs 2.778 at 2,200
  updates. Risk: one seed, early in training.
- Tokenizer **c4-a8** (tok4, codex + agy lanes): superbpe at V 12288, app rows 8x. Held-out bpb at equal bytes 1.560
  (seed spread 0.004) vs x4096 1.612 (spread 0.170). 6 of 6 phone tool names are single ids; 11.80 ids per tool call
  (-19.1%); -9.5% ids on the Metis 2 mix. Parity 7 of 7; apk tokenizers equal on the host, on-device still open.
- Data: the x4096 corpus text + 434 MB new open chat text (OpenCodeReasoning, OpenCoder, OpenMathInstruct-2, oasst2,
  AmbigQA); 498M ids. Permissive or open-model synthetic only.

## Speed
| item | result |
|---|---|
| step time, Metis 2 W3 | 276 ms per 16,384 ids = ~59k tok/s, ~51% MFU (6N FLOPs) |
| depth shape L10 | 275 ms at 137M = ~40% MFU |
| clock profile | AI-2700 -3.3% ms/update vs Training-Metis (ABCCBA), used for training, restored after |
| profile (L10) | GEMM fwd/dX 48%, flash attention 18%, elementwise 19%, dW 14% |
70% MFU is not reachable at d1024: GEMMs at ~71 TFLOPS hold 62% of the step, so zero non-GEMM time gives ~58%. Width
(d2048) took MFU from ~40% to ~51%. Kernel fusions (T5) were not started: the GPU trained Metis 2 instead.

## Training (10-minute chunks, held-out bpb after each, computed twice)
| update | held-out bpb |
|---|---|
| 2,200 | 2.725 |
| 4,400 | 2.317 |
| 6,600 | 1.946 |
Champion night 2 on the same 4 MB: 1.1735.

## Gates
Pending the end of training (prereg gates 1-3). Ask check baseline: champion asks 0 of 20 (it answers every prompt with a
tool call).

## Also tonight
- Self-STaR rounds 1 and 2: null / not exercised (system-turn hint does not steer 73M Metis).
- Recipe sweep and soup: null; seed noise floor is 2 test items.
- tok4 stage A: null (all arms within 1%); app rows were dropped as duplicates (fixed in the lanes with :dup).
- Disk filled by probe checkpoints (12 GB free at the low point); fixed, rule + SINDEX lesson.
