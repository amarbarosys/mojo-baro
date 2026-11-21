# Report: MoE expert paging on q4x (lane moe-paging, 2026-11-21)

Brief `.work/2026-11-21-moe-paging.md`, prereg `docs/lanes/2026-11-21-moe-paging-prereg.md` (frozen dff8270, both
partners before the freeze), receipts `exchange/receipts/moe-paging/`. Branch `lane-moe-paging`, not merged.

LABEL ON EVERY SPEED NUMBER: ENGINE BELOW THE AGREEMENT BAR ON UD-IQ1_M. Teacher-forced agreement against llama.cpp
on the same GGUF: ours 95.31%, control 98.44% (4 prompts x 32 ids; bar control - 2 pp; FAIL by 2 positions). The
numbers below are engine-relative (paged against unpaged, same binary), allowed by the boss pane on that condition.
They are not external speed claims.

## Result in one paragraph

Paging works and is exact: with `Q4X_PACK=experts.bin` the engine gives the same greedy ids as the unpaged path
(p11 and p12 against the unpaged arm B0, p11 to p20 across all paged arms and both passes: 114 prompt comparisons x
32 ids; plus p01-water on 32 teacher-forced positions). This was a 6 GiB VRAM expert cache test on the XTX under a
16 GB RAM cap (peak engine VRAM 11.3 to 12.5 GB, so not a proof of fit on a 12 GB card). The inclusive paged arms
(A1, A2, A2r, A4) decode at 8.4 to 10.0 tok/s cold and 9.2 to 11.1 repeat-warm; over all paged arms the range is
8.0 to 10.0 cold and 6.6 to 11.1 repeat-warm. The unpaged engine under the same cap reached 2.35 tok/s cold and 1.30
warm on its 2 prompts (it cannot pin the 39 GiB expert region and faults through the page cache). What this pager
does not give is an SSD-free warm pass: one 78-token request repeated three times still reads 146 MB per token from
the SSD. That is tier policy, not capacity (partner finding, codex): the request touches 7,417 distinct experts
(11.74 GiB) and the two tiers have 8,494 slots, but the inclusive RAM tier mostly duplicates what VRAM holds.

## What was built (P1 to P5)

```
GGUF shards (dense, tokenizer, PLE)        experts.bin (BAROXP01, 39.0 GiB)
        | mmap, uploaded once                   | one 4 KiB-aligned record per (layer, expert), checksum each
        v                                       v  O_DIRECT io_uring, all reads of a layer in flight
   VRAM dense + KV                       pinned-RAM tier (Q4X_RAM_GB) --H2D--> VRAM expert slots (Q4X_ECACHE_GB)
                                               ^ optional D2H on eviction (Q4X_RAM_EXCL=1)
   hot-expert profile (Q4X_PROFILE): counted per use, written after each request, preloads VRAM then RAM at start
```

| part | file | state |
|---|---|---|
| P1 pack format + builder | `docs/moe-xpack.md`, `serve/xpack.mojo`, `tools/moe-xpack.mojo` | built and verified: 24,576 records equal to the GGUF bytes; build 66 s, verify 43 s |
| P2 RAM tier (inclusive or exclusive) | `serve/xpager.mojo` (policy, shared with the simulator), `serve/q4x.mojo` | runs; inclusive is the default |
| P3 async SSD reads | `serve/xring.mojo` (raw io_uring), `page_keys` in `serve/q4x.mojo` | runs; reads overlap the slot choice and the RAM-hit uploads, not the layer's GEMM |
| P4 profile | `xp_profile_*`, `page_preload` | runs; end-of-pass promotion not built (no gain in the replay) |
| P5 PLE prefetch | `ple_touch` (`Q4X_PLE_PREFETCH=1`) | runs; effect not attributable (below) |
| P6 routing limit | not run | blocked behind the agreement gate (boss pane, both partners) |
| replay tools | `tools/moe-pagesim.mojo`, `tools/moe-xreplay.mojo`, `bench/q4x-page-trace.sh` | used for the prereg predictions |
| gates | `bench/q4x-agree.sh`, `bench/q4x-page-ab.sh`, `bench/q4x-page-ids.sh` | all jobs at most 300 s, RAM capped |

No existing kernel changed. One kernel added: `amar_q4x_fmv32` (the fmv dot over F32 rows). No wavewait capture was
taken for it: UNVERIFIED for `lane-merge`, which asks for one.

## Found on the way (not in the brief)

1. q4x on main could not run the only Flash-Next GGUF on disk. It was validated on the GSQ Q2_0 file (deleted
   2026-11-15); UD-IQ1_M stores the router, the hyper-connection inject and the SSM alpha/beta as F32 and the engine
   raised DictKeyError in `hc_mix`. Fixed: those rows run as stored through `amar_q4x_fmv32` (`Q4X_F2B=1` keeps the
   first fix, rounding to BF16).
2. The agreement gate then fails by 2 positions (95.31% against 98.44%). Rounding the router to BF16 or not gives the
   same top-1 ids on all 128 positions, so the rounding is not what these receipts show; other routing differences
   are not excluded. Open: a per-block dump diff against llama.cpp on the second predicted id of p03-story (index 1,
   ref 978, ours 264); the IQ1_M, IQ2_XXS, IQ4_NL and Q5_K lanes were never gated on a full model.
3. The unpaged clock cache could evict a slot the current layer already uses (a full sweep clears every ref bit). The
   pager pins slots per layer; the unpaged path is unchanged and still has this hazard at small caches.

## Arms (6 GiB VRAM expert cache, 16 GB RAM cap, NG 32, T=1 decode, card capped sclk <= 2500 / mclk <= 1250 MHz, 290 W)

| arm | pass | gen ms/token (median) | tok/s | SSD MB/token | disk wait ms/token | VRAM hit % | RAM hit % | H2D / D2H MB/token | peak VRAM / RAM (GB) |
|---|---|---|---|---|---|---|---|---|---|
| B0 unpaged, page cache (p11, p12) | cold / warm | 424.7 / 772.0 | 2.35 / 1.30 | n/a | n/a | n/a | n/a | n/a | 11.5 / 16.0 (at the cap) |
| A1 pack, staging RAM | cold / warm | 119.8 / 108.6 | 8.35 / 9.21 | 191.4 / 188.7 | 59.3 / 59.1 | 75.4 / 75.8 | 0 / 0 | 191 / 0 | 11.7 / 1.7 |
| A2 + RAM 8 GiB inclusive | cold / warm | 119.5 / 100.1 | 8.37 / 9.99 | 158.7 / 153.8 | 52.0 / 48.2 | 75.4 / 75.8 | 4.2 / 4.5 | 191 / 0 | 11.3 / 10.6 |
| A2r (A2 again) | cold / warm | 105.6 / 105.3 | 9.47 / 9.50 | 158.7 / 153.8 | 54.4 / 65.9 | 75.4 / 75.8 | 4.2 / 4.5 | 191 / 0 | 12.1 / 9.7 |
| A3 + RAM 8 GiB exclusive | cold / warm | 124.7 / 140.4 | 8.02 / 7.12 | 130.8 / 122.3 | 41.7 / 36.7 | 75.4 / 75.8 | 7.8 / 8.5 | 191 / 168 to 189 | 11.3 / 9.7 |
| A4 = A2 + profile from p01 to p10 | unseen / warm | 100.3 / 90.1 | 9.97 / 11.10 | 154.7 / 153.8 | 90.8 / 45.9 | 75.7 / 75.8 | 4.4 / 4.5 | 189 / 0 | 12.1 / 10.2 |
| A5 = A4 + PLE prefetch | unseen / warm | 121.7 / 152.2 | 8.22 / 6.57 | 154.7 / 153.8 | 52.5 / 80.6 | 75.7 / 75.8 | 4.4 / 4.5 | 189 / 0 | 12.5 / 9.7 |
| R1 = A2 env, one prompt, NG 64 | pass 1 / 2 / 3 | 97.3 / 95.7 / 98.5 | 10.28 / 10.45 / 10.16 | 168.1 / 146.8 / 146.2 | 51.1 / 45.8 / 47.9 | 72.9 / 75.5 / 75.9 | 5.5 / 5.6 / 5.3 | 210 to 187 / 0 | 11.3 / 10.1 |

Paired on p11 and p12: A2 113.0 and 155.7 ms/token cold, 99.7 and 138.3 warm; B0 410.0 and 439.4 cold, 1059.9 and
484.1 warm. Preload in A4/A5: 2,917 VRAM + 4,790 RAM experts.

## Bars

| bar | verdict | numbers |
|---|---|---|
| T1 identity | PASS | `bench/q4x-page-ids.sh`: 114 prompt comparisons x 32 ids, arms A1 B0 A2 A3 A4 A5 A2r, both passes; R1's 3 passes equal |
| T2 A2 warm <= 0.5 x B0 warm | PASS as observed | 0.154 on p11 and p12 (119.0 against 772.0 ms/token); cold 0.316. The cold pass has the same order and history in both arms; A2's warm pass follows 10 prompts, B0's follows 2, so the warm ratio is not a controlled speedup |
| T3 SSD MB/token as predicted; R1 warm <= 5 | split | A1/A2/A3 as predicted; R1 FAIL: 146.8 and 146.2 MB/token on the repeats |
| T4 A4 first request <= 0.8 x A2's SSD | PASS | 160.9 against 209.9 MB/token (0.77); over the 10-prompt pass 154.7 against 158.7 |
| T5 PLE host time halves with prefetch | not attributable | A5 0.09 against A4 15.93 ms/token, but A1 and A3 read 0.08 to 0.09 with no prefetch: the OS page cache state of the PLE pages was not controlled |
| T6 replay within 25% of the engine | PASS | A1 191.4/188.7 against 191.6/188.9; A2 158.7/153.8 against 158.8/153.8; A3 130.8/122.3 against 131.0/122.5 |
| spread | A2 against A2r | cold 119.5 against 105.6 (12%), warm 100.1 against 105.3 (5%) |

Read with the spread: A1, A2 and A4 are not separated on cold speed. A4's warm 90.1 is 10 to 14% under A2 and A2r,
one run. A5's warm pass (152 ms/token, disk wait 80.6 ms at the same bytes as A4's 45.9) ran while the disk or CPU was
busier: the box was shared (load 8 to 10) and that noise is larger than the A2/A2r spread shows. A3 is slower than A2
while reading 20% fewer SSD bytes: the device-to-host copy per eviction costs more than the reads it saves here.

## SIMULATED (not run: the card and the RAM were not free of other lanes' jobs)

Same policy code as the engine (T6 holds to 0.2%); trace-b, 833 steps.

| point | cold SSD MB/token | repeat-warm SSD MB/token | note |
|---|---|---|---|
| 24 GB card (14 GiB cache) + 8 GiB inclusive RAM | 102 | 94 | RAM hit 0%: an inclusive tier smaller than VRAM only holds what VRAM still has |
| 24 GB card + 39 GiB exclusive RAM (64 GB box) | 40.6 | 0 | every expert fits in RAM after the first touch |
| 12 GB card (6 GiB cache) + 39 GiB RAM | 40.6 | 0 | 191 MB/token host-to-device remains |
| phone, one tier of 2 / 3 / 4 GiB | 387 / 308 / 255 | same | flash MB/token for w04's S0 |

Storage replay (`moe-xreplay`, O_DIRECT io_uring on the pack): 3.5 to 4.0 GB/s at queue depth 4 to 64, 2.3 at depth 1;
in the engine 153.8 MB/token took 48.2 ms (3.2 GB/s).

## Against Betelgeuse (context only: other quant, GPU and prompts)

Its README reports 16.80 tok/s (first request after a paid warm-up) and 22.03 (repeated workload) for this model
family at IQ2_XS on an RTX 3060 12 GB with 16 GB RAM, and 0% SSD on warm passes for its DeepSeek configuration, which
routes inside a 20-expert working set per layer. Ours with a 6 GiB cache and a 16 GB RAM cap, exact routing: 9.2 to
11.1 tok/s repeat-warm (inclusive arms) with 146 to 154 MB/token still read from the SSD; about 48 of the 100
ms/token is disk wait. Part of that is this pager's tier policy (see Open 2); a routing limit removes the rest by
changing the model (P6). Betelgeuse's conditions differ in quant, GPU, prompts and routing, so this is not a ranking.

## Deviations from the prereg

- The 24 GB VRAM and 64 GB RAM points are SIMULATED only (said in the prereg).
- T3's R1 prediction (SSD-free repeats) was wrong; the replay had not been run on a single-prompt list.
- B0 ran 2 prompts, not 10; T2 is a paired comparison on those 2.
- `miss_mb_per_token` in the arm summary lines reads a wrong field (prints 0.0); the table uses the `paging` lines.
- The prereg's comparator line lacks the NG argument; the command run was `bench/q4x-page-ids.sh OUT 32 A1 B0 A2 A3 A4 A5 A2r`.
- T3's R1 miss was first explained by capacity; the trace shows the request fits (7,417 distinct experts, 8,494 slots).

## Open, in order

1. Per-block dump diff against llama.cpp (p03-story, position 1) to close the agreement gap; then the full-N gate.
2. Fewer miss bytes at this cap: the limiter is 154 MB/token of SSD plus 191 MB/token of PCIe. First candidate, from
   the R1 finding: a RAM tier that keeps distinct experts without the copy-back (keep the RAM copy when VRAM loads it,
   choose RAM victims among experts VRAM still holds); replay it in `moe-pagesim` first, the single request fits. Then: reads overlapped with the
   previous layer through MTP-draft routes, a stripped dense GGUF (saves 39 GiB of disk: `experts.bin` is a second copy).
3. A wavewait capture of `amar_q4x_fmv32`, `bench/preflight.sh` and `run-tests.sh` in the lane before `lane-merge`
   (not run in this lane: UNVERIFIED).
4. Mobile (w04): pack format, small-MoE picks, traces and one-tier flash numbers delivered
   (`docs/lanes/2026-11-21-moe-paging-answer-w04.md`).
