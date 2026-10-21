# lane-draft-overlap report (item 3 falsifier: MTP-draft expert prefetch), 2026-10-21

Branch `lane-draft-overlap`, not merged. Prereg `bench/q4x-draft-overlap-prereg.md` (commit 0c8bccc, before any run).
Instrument commit 1989f50 (`-D Q4X_LOG_DRAFT_EXPERTS=1`, default off). Receipt `exchange/receipts/draft-overlap/receipt.txt`.
A COUNT, not a timing: valid on the 2.5 GT/s link, no speed is claimed (the instrument adds a host sync per draft pass).

## Verdict: **KILL** (both lines, both K). Do not build the prefetch. STOPPED by Boss.

Pooled over all 40 arms (K=2 and K=4, summed from the receipt, matches Codex and Boss): overlap 7.36%, verify miss bytes
saved 7.33%, against the kill lines 50% and 10%.

Run: one gpu-wait job, 20 prompts, NG 64, `Q4X_TMAX=16384` (`kv 16384` read back on all 40 log runs), K = 2 and 4,
`Q4X_SPEC_P` 0.5, Strata Q2_0 pack + MTP Q8_0, warm list r3a-warm-l01. Identity PASS: log-engine ids equal the
flag-off engine on 5 prompts x 2 K (10 of 10).

| | K=2 | K=4 |
|---|---|---|
| verify windows (drafted) | 531 | 399 |
| mean draft set size \|D\| (of 512 ids) | 28.4 | 45.5 |
| **recall** (verify ids covered by D), all 48 layers | **5.66%** | **9.13%** |
| stale-draft control (previous window's D) | 6.20% | 9.71% |
| chance (\|D\| / 512) | 5.55% | 8.89% |
| precision (share of D that verify used) | 3.84% | 4.96% |
| largest per-layer recall | 7.1% (layer 41) | 10.7% (layer 2) |
| verify misses / with e in D | 50572 / 2806 | 53120 / 4793 |
| **saved fraction of verify miss bytes** | **5.55%** (3.88 of 69.9 GB) | **9.02%** (6.63 of 73.4 GB) |
| control (stale draft) | 6.36% | 9.85% |

Kill lines: recall < 50% (measured 5.7%, 9.1%) and saved < 10% (5.6%, 9.0%): both hold at both K.

Prereg vs measured: P1 recall 4% (2 to 10): K=2 5.7, K=4 9.1, inside; within 1 point of both controls: yes (0.1 and 0.6
points at K=2, 0.2 and 0.6 at K=4). P2 saved 5% (2 to 12): inside. P3 no layer at 25%: held (max 10.7%). P4 KILL: held.

## Reading
- The draft overlap equals chance and sits BELOW the stale-draft control: the draft carries no information about which
  target experts the verify pass needs. Expected from the structure: the MTP head is one block (`blk.48`) with its own
  512-expert bank, so its router ids do not index the target layers' experts at all.
- The saved share grows with K only because |D| grows (the control and chance grow the same way). At K=4 the 9.0% sits
  near the 10% line by size of D, not by signal; issuing those copies would cost about 20 wasted copies per useful one
  (precision 5%).
- Not measured: prefetch from the TARGET model's own previous-token router ids (a different source, not an MTP draft),
  or a draft with a router trained against the target banks.

## Limits
`dsum_prev` for the first window of each run is empty (the stale control starts at zero for one window of ~25). D is the
union over every row of every pass of the draft call, the most generous definition; the last-row-only variant can only be
lower. The first-pass rows include the accepted history rows.

## Cost
GPU: 50 engine runs, about 25 GPU-minutes. LOC: engine +72 under the comptime flag (lists sized 0 when off), harness 50.
No buffers added with the flag off.
