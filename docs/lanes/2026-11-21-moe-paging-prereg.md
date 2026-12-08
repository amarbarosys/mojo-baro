# Prereg: expert paging arms on q4x (lane moe-paging, 2026-11-21)

FROZEN 2026-11-21 by the commit that adds this line, after both partner reviews (`2026-11-21-moe-paging-prereg.md.codex.md`,
`2026-11-21-moe-paging-prereg.agy.md`): B0 report path fixed, identity comparator fails closed, B0 list shortened,
A4 parent fixed to A2. Deviations after this commit are listed in the report.
Scripts: `bench/q4x-page-ab.sh` (one arm per job, at most 300 s), `bench/q4x-agree.sh` (agreement gate),
`tools/moe-pagesim.mojo` + `tools/moe-xreplay.mojo` (replay, no GPU).

## Status of the engine (label on every number below)

ENGINE BELOW THE AGREEMENT BAR ON UD-IQ1_M: teacher-forced agreement against llama.cpp on the same GGUF is 95.31%
against a control of 98.44% (4 prompts x 32 ids, bar control - 2 pp, FAIL by 2 positions; the same with the router
rounded to BF16 and with the router as stored F32). The q4x engine on main was validated on the GSQ Q2_0 GGUF, deleted
2026-11-15. Decision of the boss pane (2026-11-21): the paging arms run now as engine-relative numbers; the gate for
paging is identity against the unpaged path of the same binary. No number here is an external speed claim.

## Hypotheses

- H1 (exact): paging changes where an expert's bytes come from, never which experts run. Paged ids equal unpaged ids.
- H2: at a 16 GB RAM cap the unpaged engine cannot pin the 39 GiB expert region and falls back to page-cache faults;
  one aligned O_DIRECT read per expert with all reads of a layer in flight is faster, cold and warm.
- H3: a pinned-RAM tier between VRAM and the SSD removes SSD reads on a repeated request (repeat-warm SSD MB/token near 0)
  when VRAM slots + RAM slots hold the request's expert set.
- H4: a hot-expert profile counted on other prompts raises the first-pass hit rate on unseen prompts.
- H5: asking for the per-layer embedding rows before layer 0 cuts the PLE host time of a cold pass.

## Arms (same binary, env only; VRAM expert cache 6 GiB = the "12 GB card" point; RAM cap 16 GB = cgroup MemoryMax)

| arm | env | prompts |
|---|---|---|
| B0 unpaged | `Q4X_ZC=0` (page cache + staging memcpy; the pinned mmap of 39 GiB does not fit the cap) | p11, p12 |
| A1 pack only | `Q4X_PACK=experts.bin Q4X_RAM_GB=0.2` (RAM tier = staging, 115 slots) | p11 to p20 |
| A2 RAM tier, inclusive | `Q4X_PACK Q4X_RAM_GB=8` | p11 to p20 |
| A3 RAM tier, exclusive | `Q4X_PACK Q4X_RAM_GB=8 Q4X_RAM_EXCL=1` (device-to-host copy per VRAM eviction) | p11 to p20 |
| A4 profile | A2 + `Q4X_PROFILE` counted on p01 to p10 in a run of its own (A2 is the frozen parent; each arm gets its own copy of the profile file, since the engine rewrites it) | p11 to p20 |
| A5 PLE prefetch | A4 + `Q4X_PLE_PREFETCH=1` | p11 to p20 |
| A2r | A2 (or the better of A2/A3) a second time: the run-to-run spread | p11 to p20 |
| R1 single-prompt repeat | A2 env, one prompt, NG 64, 3 passes (the shape of the Betelgeuse warm passes) | p11 |

Every arm: `Q4X_TMAX=16640`, `Q4X_ECACHE_GB=6`, NG = 32 ids per prompt, every token a T=1 step, 2 passes in one
resident process. Pass 1 = cold (empty tiers; expert reads are O_DIRECT, so the page cache cannot warm them); its
first request is reported apart. Pass 2 = repeat-warm (the same requests again). A4 pass 1 = unseen prompts with a
profile from other prompts. RAM tier 8 GiB, not more: the cap also holds about 1.5 GB of host buffers, the dense
upload's page cache and the PLE pages.

Caps not run today, said here before the runs: the 24 GB VRAM point and the 64 GB RAM point need the card and the RAM
free of other lanes' jobs (free for jobs at prereg time: about 21 GiB RAM, 11 to 19 GiB VRAM). They are answered by
the replay simulator only (same policy code as the engine), and marked SIMULATED.

## Reported per arm and pass (cold and repeat-warm apart)

gen ms/token (median over prompts, min, max) and tok/s; first request; SSD MB/token; disk wait ms/token (wall time
from the first read submit of a layer wave to its last upload enqueue); VRAM hit % and RAM hit % per routed use;
H2D and D2H MB/token; PLE host ms/token; peak engine VRAM (sample - start), peak GTT, cgroup memory.peak.

## Bars (targets; a miss means find the limiter, not delete the arm)

- T1 identity, hard: on p11 and p12 every paged arm's greedy ids equal B0's, both passes; on p11 to p20 all paged arms
  equal each other and pass 2 equals pass 1. Any difference stops the timed table. `bench/q4x-page-ids.sh OUT A1 B0 A2
  A3 A4 A5 A2r` takes the manifest of arms: a missing arm or pass file, a tag unknown to the reference, a line without
  NG ids or zero candidate comparisons is FAIL (partner finding: the first comparator passed on the reference alone).
  B0 has 2 prompts because the unpaged arm ran at 359 to 1878 ms/token in the debug and gate jobs; if B0 still dies at
  300 s, T2 is reported as not measured, with the rate it reached.
- T2: A2 or A3 repeat-warm median gen ms/token <= 0.5 x B0 repeat-warm (debug receipt before the freeze: cold 232
  against 1878 ms/token at a 12 GB cap, 20 tokens).
- T3 (changed before the freeze, after the replay): the replay says a repeat-warm pass over 10 mixed prompts is NOT
  SSD-free at these caps (VRAM 6 GiB + RAM 8 GiB hold 36% of the experts). Target = the replay prediction: A2
  repeat-warm 154 MB/token, A3 123 MB/token, A1 189 (within 25%, T6). SSD-free warm is predicted only for R1 (one
  prompt repeated): R1 passes 2 and 3 SSD MB/token <= 5.
- T4 (changed before the freeze): the replay says a profile from other prompts helps the first request (152 against
  210 MB/token) and not the 10-prompt pass (154 against 159). Target: A4 first request SSD MB/token <= 0.8 x A2's.
- T5: A5 pass-1 PLE host ms/token <= 0.5 x A4's.
- T6 replay honesty: the simulator's SSD MB/token for A1, A2, A3 (same prompts, same tier sizes, the same count of
  prompt + decode steps on both sides) within 25% of the engine's. The expert tiers start empty in every arm; the PLE
  pages and (B0 only) the expert page cache start in whatever state the OS has, said per arm from its PLE host time. Predictions (filled from the replay before the freeze commit): see the table at the end.
- A difference between two arms smaller than the A2 against A2r spread is reported as no difference.
- Context, not a bar: Betelgeuse reports 16.80 (first request after a paid warm-up) and 22.03 tok/s (repeated workload)
  for this model family at IQ2_XS on an RTX 3060 12 GB with 16 GB RAM; different quant, GPU and prompts.

## Budget

9 jobs of at most 300 s (B0, A1, A2, A3, profile fit, A4, A5, A2r, R1): at most 45 GPU-minutes, 13 GB VRAM shared and a
16 GB RAM cap each. Card capped by another lane at the time of writing (sclk <= 2500, mclk <= 1250 MHz, 290 W): the
cap line of `gpu-wait gpu` is recorded in every arm file; arms are compared only under the same cap line.

## P6 (routing limit)

Not run. It changes the model; it stays behind the agreement gate (both partners and the boss pane).

## Replay predictions (frozen with this file)

Replay of `trace-b` (p11 to p20, the first prompt+31 steps of each request; trace recorded 2026-11-21 with the engine
above), `moe-pagesim` with VRAM 6 GiB; receipts `.work/moe-paging/sim-grid.txt`. SSD wait = SSD MB/token at the
replayed device rate of 3.6 GB/s (`moe-xreplay`, O_DIRECT, queue depth 4 to 64; 2.3 GB/s at depth 1).

| arm | pass | VRAM hit % | RAM hit % | SSD MB/token | H2D MB/token | D2H MB/token | SSD wait ms/token (predicted) |
|---|---|---|---|---|---|---|---|
| A1 | cold / repeat-warm | 75.4 / 75.7 | 0 / 0 | 191.6 / 188.9 | 191.6 / 188.9 | 0 | 53 / 52 |
| A2 | cold / repeat-warm | 75.4 / 75.7 | 4.2 / 4.5 | 158.8 / 153.8 | 191.6 / 188.9 | 0 | 44 / 43 |
| A3 | cold / repeat-warm | 75.4 / 75.7 | 7.8 / 8.5 | 131.0 / 122.5 | 191.6 / 188.9 | 168.5 / 188.8 | 36 / 34 |
| A4 (A2 + profile) | cold / repeat-warm | 75.7 / 75.7 | 4.5 / 4.5 | 153.8 / 153.8 | 189.0 / 188.9 | 0 | 43 / 43 |
| first request, A2 against A4 | cold | 69.2 / 73.2 | 3.8 / 7.3 | 209.9 / 151.8 | | | 58 / 42 |

SIMULATED caps (not run; full 64-token trace-b): 24 GB card (VRAM 14 GiB) with an 8 GiB inclusive RAM tier: SSD 102
cold, 94 repeat-warm MB/token, RAM hit 0% (an inclusive RAM tier smaller than the VRAM tier holds only experts that
are still in VRAM). 24 GB card with a 39 GiB exclusive RAM tier (64 GB RAM): 40.6 cold, 0 repeat-warm. 12 GB card
(6 GiB) with a 39 GiB RAM tier: 40.6 cold, 0 repeat-warm, 191 MB/token host-to-device. End-of-pass promotion by use
count: no gain in the replay (hit rates equal within 1 point), so it is not built into the engine; the profile is.
One-tier pools for the phone lane (2, 3, 4 GiB): 387, 308, 255 MB/token of flash.

Speed prediction from these (compute about 20 to 25 ms/token on this card under the current clock cap, PLE apart):
A2 repeat-warm about 43 + 10 (H2D at 20 GB/s) + 22 = 75 ms/token (13 tok/s); A3 about 34 + 19 + 22 = 75; A1 about 84.
