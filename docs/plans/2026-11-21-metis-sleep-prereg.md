# Prereg: Metis sleep round (wake -> consolidate -> dream -> gate), 2026-11-21

Frozen by commit before any GPU minute of this round. Source idea: arXiv 2606.03979 "Language Models Need Sleep"
(Behrouz et al., Google; Brain `research/papers/2026-09-16-language-models-need-sleep.md`), adapted to a dense 72.6M
model: their low-rank expert becomes a continued fine-tune from the checkpoint with a KL anchor (the Metis trainer has no
LoRA path; at 72.6M a full fine-tune is cheaper than building one). Prior here: plain self-distill gave no signal twice
(P5a +2.30 pp; fly-connectome teacher/EMA/dreams all TIE). The untested part is the gate on each dream.

## Start point
Metis x4096 checkpoint (run of 2026-11-21, 20,595 updates, prereg 2951a4a), tokenizer x4096, trainer `metis-train.sh`
resumed from its `ckpt.gguf`. Params 72.6M. Each arm: 600 updates at S=2048 (about 1.4 GPU-min), lr 1e-4 constant then
cool 0.2, 3 seeds (1, 2, 3).

## Data
- Rehearsal: the x4096 pretraining mix, 70% of every batch in every arm (protocol: permanent rehearsal, KL anchor).
- Wake set W: Metis's own toolgate + app-tool episodes, sampled from the frozen start model at T 0.7, 8 samples per task.
- Teacher filter (NREM): keep an episode only if the checker passes it AND it has exactly one tool call per assistant turn
  and closes with `<|im_end|>`.
- Dreams (REM): Metis writes new tasks in the app's tool set (`calc`, `skill_read`) and the four trained tools; answered by
  the frozen start model; same checker and filter. Held-out families: toolgate's 56 rows and the app's 8 questions are
  never in W or dreams (dedup by family, counted in the report).

## Arms
- A0 control: rehearsal + the same number of unfiltered own episodes (no filter, no gate).
- A1 consolidate: rehearsal + filtered episodes (teacher filter), one round.
- A2 sleep: A1 then up to 3 dream rounds; a round's dreams are kept only if the round raises toolgate on a 16-row dev
  split (held apart from the 56); otherwise roll back to the previous round (frozen generator per round).

## Predictions and bars (frozen)
| measure | bar for A2 (and A1) | control |
|---|---|---|
| toolgate (56 held-out) | >= 53/56, median of 3 seeds | A0 reported beside |
| row-42-style runaway (calls per message, max over 56) | <= 2 | start model 223 |
| app check, 8 questions, final answer right (host, same prompt adapter 2563f13) | >= 3/8 | start 0/8 |
| test_bpb | rise <= 0.5% vs 1.2951 | |
| A2 - A0 toolgate | > 0, all 3 seeds | |
A missed bar stays missed. No minimum-gain kill line: a low number means find the limiter next round.

## Not exercised / known risk
- Spark serve toolgate is 0/56 from the serve/front render bug: toolgate runs on llama.cpp (oracle) for this round, and the
  bake check runs through spark one-shot.
- Thinking state: Metis has no thinking mode; written in the report anyway.
