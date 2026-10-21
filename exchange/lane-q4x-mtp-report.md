# lane-q4x-mtp: q4x MTP verify window (item 2 of plan-1234), STOPPED at MISS

Branch `lane-q4x-mtp` (from main, rebased onto d422318 before the second run). Prereg `bench/q4x-mtp-prereg.md`
(frozen before any timed run; rebase changed its commit hash, not its text). Not merged.

## 1. Bug: `mtp_pass` index out of bounds (own commit)
- Reproduced on the OLD binary `.work/flash-slim/q4x` (sha 95dcd9, built 2026-10-14): resident `Q4X_STDIN=1` with
  `Q4X_SPEC` K=1,2,4, with and without prefill, 3 prompts, 16K: 6 of 6 abort `index 2 is out of bounds, valid range
  is 0 to 1` (`exchange/receipts/q4x-mtp/repro-old-stdin-mode.txt`). The range is 0..1 for every K, so that tree sized
  the table differently from HEAD; its source is not recoverable (unmerged flash-slim build).
- The same old binary in plain CLI mode: 9 of 9 runs complete. HEAD: window n <= Q4X_SPEC + 1 = mcap by construction and
  `Q4X_STDIN` with `Q4X_SPEC` is refused with an error, so the abort is not reachable at HEAD. `bench/q4x-mtp-repro.sh`
  (K 1,2,4, full windows via `Q4X_SPEC_P=0`, 16K): 9 of 9 complete on the HEAD build and on the guarded build.
- Fix: `mtp_pass` raises a typed error when n > mcap (2 LOC, commit `fix(q4x): mtp_pass rejects a window wider than the
  tables`). Honest scope: I could not show the symptom going away on HEAD, because HEAD never showed it.

## 2. What MTP gives today
Same job, one binary, 20 prompts, NG 64, `Q4X_TMAX=16384`, warm list as R5, `Q4X_SPEC_P` 0.5, order rotated per prompt.
Read-back in the receipt per run: `kv 16384`, expert-cache slots, `spec rounds ... k K pmin P`. Identity PASS on all 40 B runs.

| run | base | A ms/token | K=2 B/A (paired) | K=4 B/A (paired) |
|---|---|---|---|---|
| 1 | eb6b49f | 30.12 | 1.0645 (1.0067) | 1.0552 (1.0747) |
| 2 (the verdict run) | d422318 + lane | 30.34 | 1.0689 (1.0252) | 1.0954 (1.0589) |

Run 2 detail (`exchange/receipts/q4x-mtp/ab-run2-main-d422318.txt`, binary sha 8fe259ad4fe6a6ff):
| arm | tokens/round | acceptance (accepted/drafted) | draft ms/round | verify ms/round | misses/round | expert miss rate |
|---|---|---|---|---|---|---|
| A | 1 | | | | | 9.17% |
| K=2 | 2.38 | 0.865 (723/836) | 1.75 | 72.4 | 90.0 | 10.81% |
| K=4 | 3.23 | 0.785 (856/1090) | 3.37 | 97.4 | 125.8 | 11.23% |

Prereg vs measured: K=2 predicted 1.00 (0.95 to 1.05), measured 1.069, outside. K=4 predicted 1.03 (0.95 to 1.10),
measured 1.095, inside at the edge. Verdict: **MISS** for both K (B/A >= 1.0). Rule from the prereg: no arm reached
B/A < 0.9, so no window tuning; stop here.

## 3. Why (what the numbers show)
- Acceptance is not the limiter: 0.87 and 0.79, 2.4 and 3.2 tokens per round.
- A verify round costs 72.4 ms for 3 rows (K=2) and 97.4 ms for 5 rows (K=4) against 30.3 ms for one decode step:
  2.4x and 3.2x one step, about the tokens gained (2.38, 3.23). Cost per token after draft: (1.75+72.4)/2.33 = 31.8 and
  (3.37+97.4)/3.15 = 32.0 ms, against 30.3 for plain decode. The window cost grows with rows as fast as the tokens do.
- B loads 1350 MB of MTP experts, so the expert cache has 10.7k slots against 12.2k (-12%) and the miss rate rises from
  9.2% to 10.8 and 11.2% of expert lookups.
- This job does not separate row-scaling ALU cost (R5 rocprof, `q4x-gemm-alu-diagnosis`) from expert fetch cost; both
  scale with rows here. NOT MEASURED: the steady-state regime (16000 ids per run, A about 20 ms/token) where the cache is
  warm. The per-process 64-token runs have A at 30 ms, so they are partly cold-cache; "short runs cannot decide this arm"
  from the quick-speed note applies to the absolute numbers, the ratio is what this report claims.

## 4. Merge notes
- Files: `serve/q4x.mojo` (2 lines at the top of `mtp_pass`, 1 line in the `spec rounds` print in `run()`),
  `bench/q4x-mtp-ab.sh`, `bench/q4x-mtp-repro.sh`, `bench/q4x-mtp-prereg.md`, receipts. Rebase onto d422318 was clean;
  no overlap with the lane-q4x-dispatch edits.
- Cost: GPU about 75 GPU-minutes (two 20-prompt runs of 3 arms, plus 4 short repro jobs). LOC: engine +3, harnesses 70.
- Memory: no buffers added.
