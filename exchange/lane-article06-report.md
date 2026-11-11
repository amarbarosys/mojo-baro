## VERDICT
PASS · article written (2576 words, 13.7 KB), 187 claims: 171 CHECKED, 9 CHANGED, 7 DERIVED, 0 FAIL; private-data grep empty
-> /home/mario/Projects/mojo/mojo-baro-lanes/article06/docs/articles/06-flash-next-on-24gb.md , /home/mario/Projects/mojo/mojo-baro-lanes/article06/exchange/article06-claims.md
Risks: (1) three thesis sentences changed (below); the boss must accept 66 GB, five rounds and the two-instrument "17 / about 20" before publishing. (2) The article is 13.7 KB, not 7 to 9 KB: the outline's 2800-word budget cannot fit in 9 KB; I cut to 2576 words and stopped where a further cut would drop a receipt. (3) CHECKED means the cited line carries the value and I read it; a lane report is a summary, so the A/B medians, gate means, rocprof lines, G1 and G4 were also recomputed or read in the raw receipts, but r1 to r3c "what changed" prose rests on the reports and commit messages. (4) Nothing was run on the GPU and nothing published.

Skills read: `article-craft` (whole file) and `verify-ai-work` (loaded with the Skill tool). Also read: articles 01 to 05 (headings, opening, 04 in full, 03's fixes section), `STYLE.md` of plate-forge.

## Plate prompt (STYLE.md skeleton, not generated)

```
cinematic photograph, a brass pneumatic-tube carrier cartridge half ejected from the open hatch of a steel tube terminal in the lower third of the frame, one narrow glass and brass tube leading away into the dark, tall archive shelving receding behind it at a three quarter angle with depth,
tack sharp focus on the cartridge, crisp edges, fine surface detail,
teal and steel palette, warm amber rim light on the cartridge,
light haze in the background only, shallow depth of field, photorealistic,
empty space in the centre of the frame

negative: text, letters, words, numbers, watermark, logo, signature, people, faces, dial markings, labels, stencils, signage, brand marks, screen content, blurry, soft focus, out of focus, heavy bokeh, motion blur, hazy foreground, flat frontal wall
```
Settings from STYLE.md: RealVisXL_V5.0_fp16, 1536 x 832, 40 steps, cfg 6.5, composite the mark 420 px wide, JPEG q88 plus AVIF q62.

Subject and why: the article's claim is that a 66 GB model runs because a narrow pinned bus fetches only the experts a token needs. A single carrier cartridge half out of a tube terminal is one expert on its way; the dark receding archive is the 66 GB that does not fit. One object, receding depth (STYLE.md rejected flat walls of repeated plates as wallpaper), centre free for the mark.

## Thesis sentences changed (receipts did not support the brief's wording)

| brief | article | why | rows |
|---|---|---|---|
| "63 GB" model | 66.4 GB | the two shards sum to 66,423,878,624 bytes (61.86 GiB); 63 is neither. `docs/BIG-MODELS.md` says 66 GB. Read from the GGUF headers: experts 34.0 GB, one 28.8 GB per-layer token-embedding table, 3.6 GB rest | 7 |
| "seven measured rounds" | five rounds | the chain has five rows with a before/after (r1, r3a, r2, r3b, r3c); r5 and the 16K lane are separate, not in 119 to 17 | 15 |
| "119 to 17 ms/token" | 119 to 17 on the profile line, 18 in the last gate job, about 20 on the generation-only timer | the profile line divides all step time by all tokens (prompt included, `serve/q4x.mojo:1897`); the later lanes print `gen ms/token`, and on it the same engine family reads 22.07 to 20.71 (r5) and 20.0 (attention lane G3). Cause of the 3 ms gap not isolated; the article says so. The r3c "17" is the A/B arm at `5f170d4` (with Q5_K, which was later reverted); the final binary's gate job read 18 (17..25) | 12, 13, 64 |
| "output byte-identical" at 16K | token ids equal on both 16K prompts across four runs, plus a byte test of the kernel (0 of 6144 bf16 outputs differ at nine lengths) | ids on two prompts are not a byte test of the decode; both are stated separately | 19, 20 |
| "77.3 -> 27.4" | kept: 77.3 is the boss clean-tree rerun A median (77.276), the lane run was 77.90; both shown | | 16, 18 |
| "NVMe 1.4-2.8 GB/s random" | 1.4 to 2.4 at expert-sized pieces | `BIG-MODELS.md` line 4 says 1.4-2.8, its own table says 1.39 to 2.43 at 0.86 to 1.35 MB; 2.82 is the 64 MB, QD 4 row | 32 |
| "r2 fused launches plus doorbell (-> 23)" | one row, but the doorbell alone is 23 to 23 and a miss against its prediction | `lane-Q4X-R2-report.md:6` | 53 |

Rounds picked for the two paragraphs: r2 (prediction 23 to 19.5, measured 23 to 23; the trace redirected the next round) and r3b (layout change moved 149 to 147 GB/s, the cause was 16 scalar inserts per 16 weights; 147 to 332 GB/s). Reason: both predictions were wrong and each changed what the next round did. r3a was the largest step but hit its prediction.

## Words per section (including tables)

| section | words |
|---|---|
| open | 158 |
| The model does not fit, so the PCIe bus is the memory | 310 |
| 119 to 17 ms/token in five rounds, each with its own receipt | 819 |
| At 16K the experts were not the problem | 564 |
| What a correct gate looked like | 508 |
| What this means, and what is still open | 141 |

## Private-data grep

```
$ grep -nE '/home/|~/|Brain|wJ[A-Z]:p|@' docs/articles/06-*.md
(no output)
```
Also empty: em and en dashes in the article and the claims file. No people names, no local paths, no pane ids in the article. llama.cpp is named only as reference, control and file format; none of its code is described.

## Things I found in the sources that you may want fixed (not touched)

- `docs/CAPABILITIES.md` (q4x paragraph) says "17 ms/token median in the gate run"; the r3c final gate job read 18 (17..25), and the same paragraph still says "Not served over HTTP; CLI only" next to the HTTP paragraph added on 2026-10-18.
- `docs/BIG-MODELS.md` line 4 (1.4-2.8 GB/s) disagrees with its own table at expert size (1.4 to 2.4).
- The 16K trace receipt (`item3/trace-long-16k-context.txt`) has a broken totals line (busy 101.8 ms, span -612.9 ms); only its per-kernel lines are usable. The article says so.
- `exchange/lane-Q4X-R5-report.md` reports r3 CPU compute on one prompt with the box under load (load 6-10); the article says "one prompt, box under load".

## Files

- `docs/articles/06-flash-next-on-24gb.md`
- `exchange/article06-claims.md` (generated; table of 187 rows)
- `exchange/receipts/article06/`: `claims-check.py` (the rows as data plus the check; `python3 -I exchange/receipts/article06/claims-check.py --write` regenerates the table and exits 1 on any FAIL), `claims-header.md`, `recompute-medians.py` and `.txt` (A/B medians from the raw receipts), `gguf-sizes.py` and `.txt` (sizes from the GGUF headers; needs `PACK_DIR` and gguf-py on the path)
