# Prereg addition: Kaggle arms K5 / K6, faithful sleep (2026-11-21)

Frozen by commit before any K5/K6 GPU minute. Lane metis-kaggle (PyTorch Metis twin, CPU parity PASS: max logit diff
0.0116, top-1 99.95%). Runs after the lane's v2 GPU job. Source: arXiv 2606.03979 Figure 1 (consolidation into a new
low-rank / MoE expert; dreaming with synthetic routing to random experts plus RL refinement).

## Start and data
- Start: Metis x4096 checkpoint (same as sleep A0-A3). Base weights FROZEN in K5 and K6.
- Rows: the metis-sleep lane's apptoolgen rows + filtered own episodes + 70% rehearsal (same files as A3 and K4);
  held-out tool family `web_fetch`; the 8 sweep questions never in rows.
- 600 updates per round, 3 seeds (1, 2, 3), lr tuned per arm on seed 1 only (3 values), then frozen for seeds 2-3.

## Arms
- K5 consolidate: one new rank-64 low-rank expert on every FFN (gate/up/down), B = 0 init, router over {base path, expert}
  per token; loss = CE on rows + KL to the frozen start model's logits (weight 0.5).
- K6 sleep: K5, then up to 3 dream rounds. Each round adds one randomly initialised expert (synthetic routing), trains on
  the round's self-generated app-tool dreams, keeps the round only if toolgate dev (16 rows) rises; ReST-EM filter on the
  dreams (keep rewarded samples only). Rejected rounds roll back.
- Comparators (already defined elsewhere): K4 (dense fine-tune, Kaggle), A3 (dense, XTX, UNREGISTERED).

## Bars (frozen)
| measure | K5 | K6 |
|---|---|---|
| toolgate 56 (llama.cpp CUDA, merged gguf) | >= 53/56 median of 3 seeds | >= 53/56 |
| held-out `web_fetch` calls right | > K4 | > K5 |
| test_bpb vs 1.2951 (forgetting) | rise <= 0.2% (tighter than dense: base is frozen) | rise <= 0.2% |
| runaway calls per message, max over 56 | <= 2 | <= 2 |
| K6 - K5 toolgate | | > 0 on all 3 seeds |
| merged gguf == trainer forward with experts | max logit diff <= 1e-3 | same |
A missed bar stays missed; a low number means find the limiter next round (no kill line).

## Phone path
Kept experts merge into dense weights -> plain Q8_0 gguf -> w04 8-case check on both phones (app result labelled
in-distribution).

## Amendment 1 (2026-11-21, before any K5/K6 run)
A per-token router is input-dependent and cannot fold into dense weights: the merge bar failed by construction
(lane metis-kaggle caught it). Split:
- K5a / K6a: router-free rank-64 LoRA expert(s), always on. Merge bar (<= 1e-3) applies; merged Q8_0 goes to the phones.
- K5b / K6b: the routed version as written above. Merge bar NOT APPLICABLE; evaluated in PyTorch with the router; a phone
  or spark path needs a router in the engine (not in scope). All other bars apply to both.
- Toolgate runs on the XTX (llama.cpp / local tools), not Kaggle CUDA: the tool executors are local.

## Amendment 2 (lane metis-kaggle, 2026-11-21, before any K5 run on either side; boss DO k5_split)
Split: K5a on the XTX = sleep arm A6 (Mojo, f932b88: XR=64 FREEZE=1 XKD=1/3, router-free, A1's data line: rehearsal +
`a1.u16` sha256 dcbcea73ebd51ad6 at emixall 0.3, lr 1e-4, no warmup, cool 0.2, 600 updates, seeds 1-3). Kaggle keeps
K5b/K6b (routed) and ONE seed of a PyTorch K5a twin. No arm runs on both sides except that twin.

K5a twin check (seed 1, Kaggle default GPU, fp16 autocast; batches replayed exactly by
`.work/kaggle/parity/windows-mix.py` from A6's stream; expert init differs: A drawn by torch, B = 0 on both sides):
| measure | bar (twin vs A6 seed 1) |
|---|---|
| loss at it 0 (B = 0, so the KL term is 0) vs A6's it-0 line | abs diff <= 0.01 (replay receipt: A1 it-0 2.69505 on the same batch is the CE) |
| logged loss, it 0, 60, ..., 540, 599 | max abs diff <= 0.08 |
| test_bpb after 600 updates | rel diff <= 0.5% |
| twin's merged weights vs its expert forward | max abs logit diff <= 1e-3 |
The card name comes from `nvidia-smi -L` printed in the run.
