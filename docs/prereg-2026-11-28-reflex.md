# Prereg: reflex (2026-11-28), frozen by this commit

Plan: `docs/plans/2026-11-28-reflex.md`. Copied from its Prereg section before any reflex result; additions below are
marked "added" and are only definitions the plan leaves open.

## Route
- Deciding route: spark under the tool-call grammar, once mojo-ablate item A2 passed its validity gate on
  `lane-ablate-evolve` (merge that branch into `lane-reflex` then). Until then every number is labelled
  "raw route": base 24 runaways of 266, and it decides nothing.
- Raw-route base, reproduced in R0 (receipt `.work/rx/r0.tsv`, run `.work/rx/r0.out`): spark of this tree
  (8a9bb9a, profile of `.work/spark-mx/src`, pack `.work/spark-mx/pack`, sha of the bake 8c8d49b0), 266 dev rows
  of mojo-ablate `.work/mx/dev.req` (n 1000, stop `[[8169]]`), greedy. Generated ids byte-identical to mojo-ablate
  `.work/mx/devbase.out`. RA 24, KEEP 1.000, CLOSE 0.988, tune split 12 runaways of 133, hold 12 of 133.

## Arms and bars
- Arms: LOOP-ban, LOOP-proj, LOOP-both, ONSET-both; controls: RAND (a random unit direction, threshold set to the
  same fire rate on tune) and STOP (fire -> stop, no rewind).
- WORKS: RA <= 17 and KEEP >= 0.80 and CLOSE >= 0.90 on the deciding route, and RAND has RA >= 30.
  PARTIAL: RA <= 27 and KEEP >= 0.80. On the raw route the same bars scale to RA <= 12 and RA <= 19 of 24.
- False fires: at most 5 % of healthy rows fire. Overhead: <= 3 % tok/s with the probe on and no fire.
- Thresholds, K, M, W are chosen on tune rows; hold rows are scored once per arm.
- A missed bar stays missed and is reported with its numbers.

## Definitions (added)
- Raw-route metrics (`.work/rx/score.sh`, on ids, no tool-call parser): RA = rows at n 1000 (a `reflex_stop`
  finish is not a runaway, it is counted under FIX only if it also closes); KEEP = base non-runaway rows whose
  generated ids equal the base; CLOSE = base non-runaway rows under the cap that end in 8169 with at most one 8172;
  FIX = base runaway rows that now meet the same CLOSE condition.
- Raw-route RAND control bar: RA >= 30 of 34 scales to RA >= 21 of 24 (same ratio as the RA bars).
- Splits: tune / hold = mojo-ablate `set/rows.jsonl` field `t` (runaway and healthy rows alternate per class).
  Probes are fit on tune-split loopcap records only. RA, KEEP, CLOSE are reported on all 266 rows (the bars) and
  per split; a tune-only win that does not hold on the hold split is reported as such.
- False-fire rate = base non-runaway rows with at least one fire / base non-runaway rows (HFIRE in score.sh).
