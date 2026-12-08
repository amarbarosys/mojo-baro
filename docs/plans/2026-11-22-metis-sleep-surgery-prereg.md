# Prereg: Metis sleep round 2 (surgery + dream arms, phone tools), frozen 2026-11-22 before any arm runs

Plan: `docs/plans/2026-11-22-metis-sleep-surgery-dreams.md`. Start = A8 s1 (params c4f37558).

## Eval: phonegate (miniagi/latent/phonegate, 64 q, dev = first 16, test = last 48)
appcheck TOOLSET=app CASES=all.tsv, GPU llama-server Q8_0, greedy, 16K ctx / 16000 max_tokens; score = `score.jq`.
Scorer fix before any arm (rows rescored offline, no rerun): number tokens keep decimals and drop a trailing dot
("477.4." missed "477.4"); memory_add / note_save score on a good call (results only acknowledge).

## Baseline (.work/pg/base, two repeats each, repeats byte-identical: repeat noise 0)
| model | all /64 | dev /16 | test /48 |
|---|---|---|---|
| A8 s1 | 54 | 12 | 42 |
| A8 s2 | 55 | 11 | 44 |
| A8 s3 | 54 | 12 | 42 |
| P1 | 53 | 12 | 41 |
Misses: wrong tool (memory_add -> now/phone, skill_read -> web_search, web_search -> note_save), calc arguments
(subtract / power / percent phrasing).

## Bars (no adoption bar, repo rule; these are predictions)
- Seed spread 1 to 2 items on test 48. An arm "beats C0" when its 3-seed mean on test 48 is >= C0 mean + 2 and no seed
  below C0's lowest seed. Guard rails every arm: toolgate 56 >= 53, dev(toolgate) >= 15/16, bpb within +0.5% of A8.
- C0 predicted test 43 to 46. D4 (shuffled labels) predicted below C0 by >= 3 (content control).
- D1, D2, D5, X1 predicted >= C0 + 2. D3, S1, S2, S3: no direction predicted (exploratory, stated as such).
- X1 NOT EXERCISED if the twins' kept dream sets have distinct 3-gram ratio within 0.02 of each other's union.

## Result (2026-11-22, serial regate .work/r2/regate.txt; parallel gates were corrupted, see docs/rules.md)
| arm | test /48 s1 s2 s3 | mean | toolgate /56 | dev /16 | kept dreams |
|---|---|---|---|---|---|
| C0 A8 recipe again | 43 42 41 | 42.0 | 56 56 55 | 16 16 16 | none |
| D0 plain dreams (T1 pool) | 45 41 41 | 42.3 | 54 54 53 | 16 16 16 | 651 |
| D1 failure replay | 43 42 41 | 42.0 | 54 55 55 | 16 16 15 | pool d1 |
| D2 counterfactual | 44 44 43 | 43.7 | 54 54 53 | 16 16 16 | pool d2 |
| D4 shuffled answers | 42 44 42 | 42.7 | 54 54 53 | 16 16 16 | 651 |
| X0 own writer, 2 pools | 45 44 44 | 44.3 | 54 54 53 | 16 16 16 | 1293 |
| X1 twins' union | 43 41 41 | 41.7 | 55 55 53 | 16 16 16 | 1304 |
- X0 PASS (mean C0 + 2.3, lowest seed 44 >= 41). D2 MISS (+1.7). D1 MISS (0). Guard rails pass in every run.
- D4 content control FAILED: shuffled final answers lose nothing vs D0 (42.7 vs 42.3). The gain is not in the answer text.
- X1 NOT EXERCISED: union distinct 3-gram ratio 0.144 vs X0 0.154 (rule: within 0.02); and lowest arm.
- Reading: X0 vs D0 is the same writer at 2x dreams: +2.0. Dream count (call rehearsal) is the lever seen here;
  the twins' second writer (X1) did not add diversity. Next: dream count sweep (1x / 2x / 4x) on D2-style edits.
- Dream-count sweep (same writer A8 s1, serial gates, .work/r2/sweep-x4.txt): 1x D0 651 kept 42.3; 2x X0 1,293 kept 44.3;
  4x X4 2,565 kept 44 43 44 = 43.7 (toolgate 53 54 54, dev 16). 4x is not better than 2x: the curve peaks at 2x.
  Seeds 1-2 of 4x first crashed on a full /home (write() failed) and were retrained; their pre-crash gates were set aside.
- D5 SkillOpt dream writer (fork d002f8b env metis_dream, optimizer claude_code_exec, target A8 s1 on /v1, 1 epoch,
  4 steps): NO SIGNAL. Selection 7/40 kept with the initial skill; every candidate rejected (best 0.175 = initial;
  train batches 2/20). In chat mode Metis answers the writing instruction with a tool call (`</tool_call>` as the
  "question") or a sentence about the tool, so a system-turn prompt does not steer a 73M writer. The completion-mode
  writer (hint continuation, metis-appdream dream) keeps 651 of 1,600 episodes. D5 arms not trained.
  Next form, if tried: SkillOpt on the completion prefix (hint words / few-shot lines before the user turn), not on a
  system prompt.
- S1 surgery alone (no sleep), A8 s1 with the top-k "fire more on failure" units zeroed (kind-matched rank, real 444
  vs null 3 units at t>3; .work/r2/s1-ksweep.txt, serial gates): k16 test 41, k64 41, k173 39 (A8 s1 42); toolgate 55 / 54 / 54,
  dev 16. Zeroing failure-correlated units does not help by itself; the units carry signal the model uses. S1 proper
  (k16 start + X0 sleep) is the next test: does the sleep re-learn those paths better.
- S1 proper (k16 ablated A8 s1 + X0 sleep, 3 seeds, serial gates, .work/r2/s1x0.txt): test 45 44 44 = 44.3, equal to X0
  (45 44 44); toolgate 52 54 53 (X0 54 54 53), dev 16. MISS vs X0: the sleep re-learns the ablated paths and gains no
  more. Surgery by failure-correlated ablation is closed for this target; an implant (S3) is the remaining surgery form.
