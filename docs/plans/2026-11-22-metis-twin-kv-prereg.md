# Prereg: Metis twins, KV handoff with roles (frozen before any S2 run)

Lane metis-twin. Model: Metis x4096-p1-a8 (params c4f37558), bake at 65d5cc1, pack c492ed9e, spark twin build 2ed5ac4.
Mechanism proven first (57d9f5b): twins and a full-context handoff are byte-equal to one engine (20/20 each, reverse arm
differs 20/20). So a handoff with no role change cannot differ from one model; every arm below changes the role.

## Shared rules
- Greedy (temperature 0), every A and B turn capped at max_tokens 16000 with the template's stop tokens (16K floor);
  TMAX 16384 (spark profile). Token-by-token prefill on every arm (the handoff path), so arms differ only in content.
- Arm identity per run: ready line `"twins":2`, pack paths, engine sha, read back into the arm file. Any `"error"` line = FAIL.
- One process per run; arms interleaved per item (item i: all arms, then item i+1).
- Controls on every task: text handoff, single model, empty KV, shuffled KV, corrupted KV (below).

## Task 1: planner -> tool caller (toolgate, 56 held-out questions: js 30, brain 20, web 6)
- A: system + user question, assistant `<think>` only, stopped at `</think>`.
- B, KV arm: kv_from A, kv_keep = A's prompt + plan length; B's own text appended: `<|im_end|>` + user turn
  "Call the one tool that answers it." + assistant `<think>\n</think>\n`. B emits the call; the real tool runs
  (metis-tools.sh); B writes the final answer in the normal second turn.
- Text arm: B gets a fresh prompt: system + question + "Plan: " + A's plan text + the same B turn (full prefill).
- Single arm: the plain toolgate turn (one model, no A).
- Empty KV: A's prompt with an empty plan (`<think>\n</think>`), then the B turn.
- Shuffled KV: A's KV from item (i+1) mod 56, B's turn and question for item i (B sees item i's question in its turn).
- Corrupted KV: A's KV after a prompt of uniform random ids of the same length.
- Metric: used / 56 (toolgate scorer, unchanged), valid calls, calls per message, B prefill tokens, wall time.

## Task 2: solver -> checker (arithmetic, no tools)
- Calibration (does not count): single model on 100 arithgen items over 5 operand sizes; the size band with single-model
  accuracy 30-70% is chosen; if none, the nearest band and the miss is stated. Then 80 fresh items (new seed) from that
  band are frozen in `docs/plans/2026-11-22-metis-twin-task2-items.jsonl` before any arm runs.
- A: solves in `<think>` and answers. B, KV arm: A's KV, then user turn "Check the work above. Give the final number."
- Text arm: B gets question + A's full text + the same check turn. Single arm: one model, one pass (same items).
  Same-compute single arm: one model, then the check turn appended to its own text (two passes, one engine, no handoff).
- Empty / shuffled / corrupted KV as task 1.
- Metric: exact final number accuracy / 80.

## Predictions (frozen)
- P1 (mechanism): KV arm and text arm agree within 3 items on task 1 and within 4 on task 2.
- P2 (speed): B prefill tokens in the KV arm are at most 25% of the text arm's on both tasks.
- P3 (content carried): KV arm beats empty KV and shuffled KV by at least 3 items each on task 1; on task 2 by at least 4.
- P4 (roles): task 1 KV arm vs single arm: predicted -2 to +4 items (the plan step is new to Metis's training format);
  task 2 KV arm vs single arm: predicted 0 to +6. No adoption bar (repo rule): any same-job gain with identity lands.
- P5 (corruption): corrupted KV is the lowest arm on both tasks.
A miss is stated as a miss with its number; the next step is to find the limiter, not to drop the lane.

## Amendment 1 (2026-11-22, before the first scored run; predictions unchanged)
- Task 2 calibration (`bench/metis-twin-task2.sh calib`, 100 seeded text items, 5 bands): 0/20 in every band, even 1-digit
  addition. Without tools Metis writes invented run_js / brain lines instead of a number. Task 2 as written is NOT EXERCISED.
  `arithgen.mojo` builds token sequences for another toy model, so the items came from a seeded awk generator instead.
- Task 2b replaces it: solver -> checker with the tools rendered, 40 held-out calc rows (odd lines, never in toolgate),
  truth = the row's calc result; A runs the full agent (may call calc), B gets A's whole conversation as KV plus
  "Question: q / Check the work above. Give the final number." and may call calc again. Same arms and controls.
- B's turn carries the question in every arm (task 1 and 2b), so shuffled KV differs from the KV arm only in the KV.
- Text arm: A's plan (task 1) or A's answer (2b) goes into B's own user turn as "Plan: ...", never in A's layout (that
  re-tokenizes to the KV arm's exact ids). Same-compute single arm dropped: byte-equal to the KV arm by the twin gate.
- Prefill is reported as positions prefilled per B arm, summed over its tool rounds.
- Driver smoke (6 rows, not scored): single 6/6 used, so the hand-rendered chat format keeps toolgate-level accuracy.

## Amendment 2 (2026-11-22, after task 1 v1 and task 2b; predictions unchanged)
- Task 1 v1 limiter, read from raw turns (probe, 4 rows): A's plan is right (vocab row: "Grep bench for vocab, file names
  only."), B ignores it and emits Metis's commonest js template (read a file, count lines) with an invented path. B's
  turn forced an empty `<think>\n</think>` before the call; in training every call follows its own plan in the same
  think block. v2: B's turn (and the text arm) end with an open `<think>\n`, B writes its own plan.
- Toolgate pick de-duplicated (e4c1914): task 1 v2 runs on 56 distinct rows; v1 numbers are reported on 49 distinct.
- Task 2b result (v1 B turn, 40 calc rows, scored): single 8, kv 14, text 8, empty 16, shuffled 8, corrupted 0;
  24 window-full turns. Task 2b reruns with the v2 B turn too.
