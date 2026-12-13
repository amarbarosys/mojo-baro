# Preregistration: lane features, T2 loop (frozen by commit before any timed or agreement run)

Engine under test: `.work/feat/loop/out/engine-dense` (dense, q4 pack `.work/engine-pack-q4` and kq pack
`~/.cache/baro/ornith-1.5-9b/packs/kq`), base `.work/feat/loop/out/engine-base` built from 652dcfd.
Every run: `BARO_TMAX=16384`, `gpu-wait run --timeout S --vram G --mem M`, env inside the queued command, arm parameters
read back from the done line (`draft_src`, `gforced`, `think_*`, `preempted`, `path`), `fail` word read on every run.
Fixed-length throughput and id-comparison runs use `n` = 256 (the exempt class of `bench/min16k.sh`: fixed-length ids
compared id by id, window >= 16384); runs that end by themselves (regex, schema, think, preempt) use `n` = 16000.

## 0. Identity (design rule 5), all new fields absent, new env knobs unset

Claim: the 20 `bench/mtp-prompts` (n = 64, default MTP spec) give the same ids and the same `path` word on
engine-dense as on engine-base. Bar: 20 of 20 equal ids, 20 of 20 equal `path`. A run where either engine fails to
print its `ready` line voids the arm.

## 1. Regex (item 5)

Ten patterns, each fully matched by the reply under `python3 re.fullmatch` (inline in `check.sh`). Patterns are
bounded (the reply ends at the first accepting state, so an unbounded `+` would end after one repeat). Bar: 10 of 10
full matches, `grammar` word `done`. One pattern a token cannot start (`[^\x00-\xff]` written with the raw bytes) and one
that does not compile (`(abc`) return an error line whose text starts with `regex:`.

## 2. Jump-forward (item 4)

Twenty schema requests (4 corpus schemas x the first 5 mtp prompts), one engine process, per-request arms:
A = `jump_forward:false`, A2 = same again (same-arm control), B = `jump_forward:true`, all T = 0, n = 256.
Forced tokens are the only legal token at their position, so ids should equal masked decode up to the numerics of the
replay rows. Verdict is id-sequence equality per prompt (a deviation from "teacher-forced": the forced run feeds ids
itself, a reference `force` list cannot be combined with it).
Bars: A2 equals A on 20 of 20 (determinism of the control); B equals A on >= 18 of 20; every B reply is valid under its
schema (`grammar` word `done`, `grejected` 0, `gdraws` == `gaccepted`); `gforced` > 0 on at least one prompt of each
of the 4 schemas. Prediction (perf, same 20, tok/s_gen B / A): 1.03, range 0.90 to 1.10 (a forced run replaces k
m = 1 steps by one k-row window, but every forced token adds one first-byte probe and one mask walk of about 10 ms).
Grammar compile time is reported, not fixed.

## 3. Thinking budget (item 8)

Prompt chosen before the run: Qwen chat template, user turn "A train leaves at 3 pm at 60 km/h ...", `<think>` opened by
the template; `think_end` / `think_close` ids from the pack tokenizer.
- budget below the natural think length (budget = 40): `think_tokens <= 40 + k` (k = 2) and the reply continues after
  the close (tokens after the close ids, finish `stop` or `length`); `think_forced` = `budget`.
- budget above the natural length (budget = 15000): ids identical to the same request without a budget, same process;
  `think_forced` = `none`.
- entropy rule: `think_entropy` = 100 with `think_entropy_run` = 8 (every position is under 100 nats, so it must
  fire at about 8 tokens: `think_forced` = `entropy`); `think_entropy` = 0 never fires (`none`, ids equal the no-rule run).
Bars: all four hold.

## 4. Draft sources (items 3 and 12), teacher-forced agreement

Reference ids: the m = 1 path (`draft:"off"`, `BARO_SPEC=0`), 20 prompts, n = 64, ids saved per prompt. Candidate: the
same prompt with `force` = the reference ids and the source on (`draft` hint `ngram`, `suffix`; suffix corpus filled by
a prior pass over the same prompts, so matches exist). Window path agreement = `forced agreement` of the candidate.
Same-arm control = the `draft:"off"` run with the same `force` list. Bars: control mean >= 99.9%; per source: mean >=
control mean - 2.0 pp and min over the 20 prompts >= 90.0% (the min bar of `bench/force-ab.sh`; the unpatched base
already misses 100% on p03). `draft_src` shows drafted > 0 for the source under test or the arm is void.
Compose with MTP: the per-step choice uses `cfg.spec = False` for steps that carry a proposal, which is what W-3 would
do inside `step_window` (W-3 is not in HEAD; this lane does not depend on it).

## 5. Draft sources, speed (20-prompt median of tok/s_gen, n = 256, k = 2)

Arms alternate in one gpu-wait job, three rounds, one engine process per arm per round; the number of an arm is the
median over rounds of the median over the 20 prompts, with min and max over rounds. No minimum-gain bar; a miss means
optimise.
q4 pack arms: M = MTP k = 2 (default), N = ngram only (`BARO_SPEC=0 BARO_NGRAM=1`), NM = ngram + MTP
(`BARO_NGRAM=1`), SC = suffix cold (`BARO_SPEC=0 BARO_SUFFIX=1`, first pass), SW = suffix warm (second pass over the same
20 prompts, upper bound by construction: the corpus holds the exact text).
kq pack arms: P = no draft (`BARO_SPEC=0`), N, SC, SW.
Frozen predictions (ratio to M on q4, to P on kq):
- N / M = 0.80 (0.70 to 0.90): a window row costs more than an m = 1 step (batching cliff, MEMORY: m = 3 window), and
  prompt lookup on free chat text accepts rarely; N / P(q4 no draft) = 0.95.
- NM / M = 0.99 (0.95 to 1.02): proposals are rare on chat text, MTP keeps carrying the steps.
- SC / M = 0.80 (0.70 to 0.90), same reason as N.
- SW / M = 1.15 (1.00 to 1.35): the warm index drafts the exact earlier text, acceptance near 100%.
- kq: N / P = 0.95, SC / P = 0.95, SW / P = 1.30 (1.10 to 1.60); if the kq trunk does not run an m > 1 verify window
  the arm is reported as the limiter, not as a speed number.
Falsifier: `draft_src` drafted == 0 on an arm that names a source voids that arm.

## 6. Preemption (item 21)

BARO_SEQS engine (dense, seq cap built in), T = 0 and T = 0.8 seeded (seed 11). A low-priority request (priority 1,
n = 256) alone vs the same request with a burst of N+1 priority-9 requests arriving after it started. Bars: ids of the
low-priority request equal in both runs at T = 0 and at T = 0.8; `preempted` >= 1 in its done line; the first-token
time of the first burst request with preemption is lower than without (same job, measured once per arm; no number is
predicted, the direction is the claim).
