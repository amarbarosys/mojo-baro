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

## Amendment 1 (2026-11-21 17:5x, before any A2 run and before any arm result; bars above unchanged)
Reviews: agy `2026-11-21-metis-sleep-loop.agy.md`, codex `2026-11-21-metis-sleep-loop.md.codex.md`, boss decisions.
- **Dream falsifier before A2.** 100 tasks from the dream writer on the start model (seed 99). Each question is
  normalised (lower case, digit runs -> 0, any word with `/`, `.` or `_` -> `<p>`). REM is falsified, and A2 is not
  run, when the 4 most common normalised questions cover more than 70% of the kept dreams. The distinct 3-gram ratio
  is reported beside it. The writer's 3-word hint comes from W by construction, so templates are counted on whole
  questions.
- **Dev gate unchanged** (16 rows, js 7, brain 6, web 3). The start model scores 15/16, so A2 can keep at most one
  round; no row exercises calc or the app's skill reader. A 48-row app-native, family-disjoint dev split is for the
  next prereg.
- **Arms added, UNREGISTERED** (reported apart from A0-A2, 3 seeds, same schedule): A3 = A1 episodes + app-toolset
  rows (apptoolgen.sh, web_fetch held out). A4 = A1 episodes + verified reference rows (`.work/tooldata/*.train`,
  toolgen-checked) for the W families of every kind whose own keep rate is below 30% (calc: 59 of 5,696).
  A5 = rehearsal 50% + reference rows of all W families 20% + A1 episodes 30%.
- **Report** adds paired A1 - A0 and A2 - A1 per seed, accepted rounds, updates, and supervised ids by family.

## Amendment 2 (2026-11-21 18:2x, before any A4 or A4b gate result; bars unchanged)
- **Arm A4b, UNREGISTERED:** A1 episodes + 2,133 calc rows written by gpt-oss-120b (Kaggle teacher,
  `.work/kaggle/teach/calc-teacher.train.jsonl`), one calc call each. Rechecked here: 0 rows share a calc family with
  the held-out files, 0 hold the app case 17.3*41.9, 2,133 of 2,133 results equal `.work/calc`. 708 of their 715
  distinct expressions are W calc train families, so A4 (toolgen template rows) vs A4b (teacher word problems) compares
  target phrasing on the same families. Same schedule and gates as A4.

## Amendment 3 (2026-11-21 19:0x, before any A6 update; bars unchanged)
- **Arm A6, UNREGISTERED (K5a on the XTX):** the A1 data line (rehearsal 70% + a1.u16 30%, emixall) through the
  sleep-trainer path on main f932b88: frozen base, rank-64 expert on w1/w3/w2, KL to the start model weight 1/3,
  router-free (XE 1), lr 1e-4, no warmup, cool 0.2, 600 updates, seeds 1-3. Gated like A1 on the folded
  `m/merged.f32` (merge bar of the sleep-trainer lane: max |dlogit| <= 1e-3). Runs after the dense arms; trainer
  binary built from main (the dense arms keep the pre-merge q2048s, f558b30cbfa69d4b).

## Amendment 4 (2026-11-22 01:5x, after the queue of A0/A1/A4/A5/A6 seeds 1-3; before any A7 update; bars unchanged)
- **Result that motivates it:** A6 (expert, KL 1/3 to the start) kept bpb (+0.06%) but runaway stayed 223 and toolgate
  49-50/56; dense A1/A4/A0 removed runaway (max 1) and reached up to 55/56 but rose +0.9% bpb.
- **Hypothesis:** the KL term pulls the expert back toward the start model, which IS the runaway policy; the frozen base,
  not the KL, protects bpb.
- **Arm A7, UNREGISTERED:** A6 exactly (same a1.u16 line, rank-64 expert w1/w3/w2, frozen base, lr 1e-4, 600 updates,
  seeds 1-3, folded merged.f32) with **KL weight 0** (`xkd=0`, read back from the train log before the arm counts).
- **Predictions (frozen):** runaway max_per_msg <= 2 in >= 2 of 3 seeds; toolgate >= 53/56 median; test_bpb rise <= 0.5%.
  If runaway stays > 2 with KL 0, the expert's capacity/placement (FFN only, rank 64) is the next suspect, not the KL.
- **Not done, and why:** mistake->repair ("nightmare") rows. The trainer has no loss mask, so mistake tokens in a row
  would be trained as targets; rows need a mask in the corpus format first (M effort).
- **A7 result (2026-11-22 02:05):** xkd=0 read back from the train log. bpb 1.29722 / 1.29728 / 1.29751 (+0.17-0.19%, PASS),
  toolgate 49 / 50 / 49 (MISS vs 53), runaway max_per_msg 223 in all 3 seeds (MISS vs <= 2), app final 0/8, app-name valid
  0-1/8. **Verdict: the KL anchor is not what blocks the stop behaviour.** Next suspects: the expert's capacity and place
  (rank 64, FFN only), and the data (the A1 line teaches one call per turn but toolgate row 42's context is out of
  distribution). Mistake->repair rows still need a loss mask.
- **A3 result (UNREGISTERED, 2026-11-22, seeds 1-3, dense, A1 episodes + app rows):** bpb 1.30668 / 1.30636 / 1.30685 (+0.9%, MISS), toolgate 52 / 52 / 51, runaway max 1 (PASS), app check with app names final 6/8 in all 3 seeds (PASS vs >= 3/8; start 0/8), dev 16 / 16 / 13. First arm that passes the app bar; P1 continued pretraining with tool rows (docs/plans/2026-11-22-metis-p1-prereg.md) reaches 7/8 at bpb 1.2330 without a sleep arm.

## Amendment 5 (2026-11-22 06:4x, before any A8 update; bars unchanged)
- **Arm A8, UNREGISTERED:** the A6 expert path (frozen base, rank-64 expert w1/w3/w2, KL 1/3, lr 1e-4, 600 updates,
  folded) on the A3 data line (A1 episodes + app rows), started from **P1** (`.work/ov/p1/m/params.f32`, TAG -p1), seeds 1-3.
- Prediction: bpb within +0.5% of P1 (1.2330), dev >= 15/16, app finals >= 6/8, toolgate >= 53/56.
- Context: A3 on P1 (dense) gave dev 16/16 and app 6-7/8 at bpb +1.5% (seeds 1-3: 1.2521 / 1.2519 / 1.2513);
  P1 alone dev 9/16.
- **A8 result (2026-11-22 06:48, seeds 1-3, from P1):** bpb 1.23353 / 1.23338 / 1.23337 (+0.03% vs P1, PASS), toolgate 56 / 55 / 54 (PASS), dev 16 / 16 / 16 (PASS), app names final 7 / 7 / 6 (PASS), runaway max 1, base frozen (cmp OK) in all seeds. **Every prediction met in every seed.** Recipe: continued pretraining with tool rows (P1), then the frozen-base expert on episodes + app rows. Best checkpoint: s1 (params sha c4f375584e0c5435).
