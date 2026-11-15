# Report: away-run Sonnet lane (2026-11-15)

Branch `lane-away-sonnet`, worktree `../mojo-baro-lanes/away-sonnet`, base main 3ba6c8b. "DONE" means a check that
exercises the row the way a client meets it passed, and the same line names it. Everything else says UNVERIFIED and what
is missing. Arm read-back and receipts: `exchange/receipts/away-sonnet/`.

## Job 1: FSM rows

| Row | Status | Evidence |
|---|---|---|
| C15 shim `tune_count` | DONE: `shim-tune-count-check` ran on the card (gfx1100, under `gpu-wait`): counts 1, 1, 2, 3, PASS | `c15-shim-tune-count.txt` |
| A-M13 text between tool calls | DONE: the base parser returned `before` for `before / call / middle / call / after`; the fix returns all three pieces in the non-stream and the streaming parser; `cargo test` 145 + 24 pass | c8320d0 |
| B-M1 live fail word -> 502 | DONE: real engine + real `baro-serve`, `BARO_TEST_FAILWORD=1` gives HTTP 502 `engine_invalid_tokens` (fail word 1); the same engine without the knob gives 200; wire probe: done line `fail:1` (cand), `fail:0` (control, base) | `http502/`, `wire-live/`, a4e0f2c |
| B-M13 `captured` | DONE live: cand done line `captured>0` on a `capture` request; control (engine started without `BARO_CAPTURE`) and pre-fix base eb35717 show no field | `wire-live/verdict.txt` |
| C6 `grejected` on a served grammar | DONE live for the wire word: a `schema` request ends `grammar:done, gdraws 8, gaccepted 8, grejected 0`; control and base lack the field. UNVERIFIED: a non-zero `grejected` (no live knob makes the matcher reject a draw) | `wire-live/verdict.txt` |
| B-M7 KV pool exhaustion | DONE for mid-decode exhaustion: `BARO_SEQS=3 BARO_KV_POOL=1`, two n=16000 requests: cand error line `kv pool exhausted at pos 8191` then `finish:"error"`, engine alive (next request ok); pre-fix base: same error line then `finish:"cancelled"`. The brief says 429, but 429 is the admission refusal `kv pool full`, a different path, NOT EXERCISED; mid-decode exhaustion is a 502 | `wire-live/kvfull-*` |
| B-M4 | NOT TESTABLE as a symptom: `git show 4f05e45` only routes four hand-written writes of the same field values through `Checkpoint.install` / `set_valid`; no request can observe a difference. The CPU test stays the check | |
| B-M2 probe | NOT TESTABLE on a served request: the leak window is the lines that `continue` before the reset (control lines that decode nothing, the a3b/a3c batch modes); every served request resets in its own parse block | |
| B-M10 | NOT STARTED (the hang guard lives in the expert tier, needs a MoE pack in tier mode and a stalled doorbell) | |
| spark half of B-M14 | NOT STARTED (needs a spark engine and a semantic input file) | |

How the live fail word works: the engine zeroes the megakernel counters per request; the test knob writes `fail=1`
right after, so the real barrier code sees a non-zero fail word and the run ends with invalid tokens. No kernel change.

## Job 2: Qwen2.5-0.5B token 0

NOT STARTED.

## Mistakes

- Sent `herd tell ... DONE job1-C15` before the report file existed. Rule: write the report line, then tell.
- A control arm of the capture probe kept `BARO_CAPTURE` set, so the control showed the feature (`captured` on every
  request): a control must drop the env that enables the feature, not only the request field.
- The grammar probe ran on a pack with no `tokenizer.json` and returned an error line, read as a missing field.
  Read the arm's log before reading the check name.
