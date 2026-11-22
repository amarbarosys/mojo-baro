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
