# Multi-model fusion program (2026-11-30)

Ask (Mario, 2026-11-30): mojo-baro runs several models together (big + small, several smalls, the same model
several times, several personas), fuses them, uses latent communication and everything we know, ships the best
settings as the standard; up to 25 of the most interesting combinations; receipts kept; housekeeping between rounds.
Goal picked: **quality first** (beat the best single member on held-out tasks); speed is reported, not gated.

## What the records already say (do not re-run)

| claim | receipt | consequence |
|---|---|---|
| a second model as drafter loses to MTP (84.2% vs 87%, +38% weight reads) | `~/Brain/mojo/mojo-baro/briefs/2026-10-17-orca27b-plan-latent-bridge-and-pair.md` | no "small drafts for big" arm |
| raw hidden handoff across models fails (24-27/120 vs text 79/120) | E8, `research/2026-11-19-family-latent-merge-index.md` | latent arms only with a trained translator, or same weights |
| same-model graft inert (E11b 0/100), same-weight KV handoff did not pay | AMDHQ archive, metis twins card | latent arm = cheap control row, not a headline |
| no latent arm has beaten its text control | latent skill rule 1 | every latent arm carries text, no-content and shuffled controls |
| one engine decodes N slots in one step; a row costs ~26% of an m=1 step | `docs/design/multi-session-serve.md` | same model N times = no extra weight bytes, ~1.8x step time at 4 rows |

## Mechanism

```
request line  fuse: {group G, weight w, mode logprob|logit|contrast, alpha}
                |
serve_seqs ---- admits every member of G; holds G's decode until all members passed prefill
                |
step_rows ----- logits_d rows r1..rk of G (each member its own prompt/persona, own KV)
                |  amar_fuse_rows: per row log_softmax (logsumexp), fused = sum w_r * lp_r
                |  (contrast: lp_big - alpha * lp_small; plausibility mask from the big row)
                v
              one draw (argmax / sample_row) -> same token appended to every member's toks
```

- Same pack, k personas: k slots of one engine (zero extra VRAM for weights). Hook: `serve/rows.mojo:152`, where
  all m rows' logits sit contiguous in `b.logits_d` before the per-row draw.
- Different packs (9B + 27B, 9B + 9B'): two engines in lockstep over a step protocol (`fuse_step` line: engine
  emits top-K log-probs, reads the chosen id). Phase 6, after phase 4 has numbers.
- Latent rows: member B starts from member A's KV after A's private "think" prefix (same weights only; the records
  say cross-model needs a trained bridge, out of scope until a same-model arm wins).

## Phases

| # | item | check | LOC |
|---|---|---|---|
| 0 | 500 latest papers -> brainnet `papers-model-fusion`; 5 haiku agents distil them into `latent` hub reference `fusion.md` (levers, their numbers, controls); 2 sonnet agents merge latent/alife/ple paper nets | arxiv-net PASS line; reference cites paper ids; brain-ask hits | 0 code |
| 1 | `amar_fuse_rows` kernel + byte test against a host oracle (f64 logsumexp) | `kernels/test_fuse_rows.mojo` exact at real vocab | S |
| 2 | `fuse` request field, group admission, lockstep hold, one draw per group, all members get the token | 1-member group == plain request, ids byte-equal 20/20 (inert-flag guard); 2 identical members w=.5 == single (math identity) | M |
| 3 | quality harness `bench/fusion/`: GSM8K + synthetic multi-hop held-out (LATENT-BRIDGE P2 items, `ec4d688`), exact-match scorer in Mojo, 16K window, max_tokens 16000 | scorer self-test; same-arm control twice gives the same score | M |
| 4 | round 1: up to 25 arms on a 60-item dev subset, predictions frozen by commit first | receipts `exchange/receipts/fusion/r1/` | 0 |
| 5 | round 2: top 5 arms + best single on the full held-out set; paired difference, one-sided 95% bound | bar set before the run: fused > best single member, lower bound > 0 | 0 |
| 6 | cross-model step protocol, only if a round-2 arm wins or Mario asks | 2-engine lockstep identity | L |
| 7 | winner -> default profile (`docs/settings.toml`, `baro-serve --fuse PRESET`), BASELINE + Brain + wiki lines | one HTTP chat request through baro-serve with the preset | S |

## Arm menu for round 1 (final 25 picked after the haiku reference lands)

Same pack, k personas (Ornith-1.5-9B kq unless noted):
1. single, plain (control). 2. single, same arm twice (determinism control).
3. 2 identical members w=.5 (identity control). 4. 3 personas (solver, skeptic, checker), equal log-prob.
5. 5 personas, equal. 6. 3 personas, confidence-weighted (weight = 1 - normalized entropy per row per step).
7. 3 personas, max-confidence route per step (pick, not average). 8. persona minus plain contrast (`lp_p - a*lp_plain`, a = .3, .5).
9. CoT-on member + CoT-off member. 10. 8 personas (MROWS limit).
Cross-pack (phase 6): 11. Ornith-9B + Qwythos-9B. 12. 27B + 9B log-prob. 13. 27B - a*9B contrastive decoding.
14. 27B + two 9B personas. 15. same-weight KV fork, member B reads member A's think prefix (latent row, with text control).
Strong non-fusion baseline at equal row count: self-consistency (k samples, majority vote of final answers).

## Rules carried

16K window floor; exact-match or teacher-forced gates, never greedy-64 equality; arm identity read back from the
running engine (P1); fail word read on every run; predictions frozen before each round; gpu-wait cap 2; receipts
copied to `exchange/receipts/fusion/` (`.work/` is not storage); housekeeping between rounds (`lane-status`, free
`.work` arms, empty gpu-wait queue, VRAM back to the desktop floor).

## Phase 8: fused brain (Mario 2026-11-30)

k thinker members (personas or same-family models, own KV, no text out) send latent rows to a small trained
router/bridge; one CoT speaker writes the answer. Supersedes the never-run LMAS-1 prereg. Rungs 0-4 (round 1;
text notes; zero-train soft rows; trained bridge on dumps; full brain vs the best single 27B thinking), each with
text, no-content and shuffled-latent controls. Detail and odds: `~/Brain/mojo/mojo-baro/2026-11-30-fusion-possibilities.md`.
