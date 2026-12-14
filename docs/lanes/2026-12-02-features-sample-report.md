# Lane features, T1 sample: report (2026-12-02)

Builder T1 (sonnet). Skills loaded before the first write: mojo-baro, gpu-kernels, bench-gates, mojo-dev, wavewait,
model-bringup (plus the linked copies corewait, mojo-dev, bench-gates, mojo-baro, model-bringup, gpu-kernels, wavewait
under `.claude/skills/`). Items 1, 2, 9, 10, 29 and W-3 of `docs/design/features-lane.md`.

## Commits (pathspec, in order on lane-features)

| Commit | What |
|---|---|
| a422faf | W-3 (`serve/window.mojo`, `ngram_n == 0` guard) and every table 3.1 field marked P in `SampleParams`, defaults, parsing, fuse_mode up to 4; `test_serve_proto` |
| 16ece35 | `kernels/logit_shape.mojo`, `serve/samplers.mojo`, oracles in `serve/sample_ref.mojo`, `kernels/test_logit_shape.mojo`, window hook, mkrows, check.sh, prereg |
| d5bfd7f | item 9: `amar_fuse_bias`, `amar_fuse_vote`, rows hook, `kernels/test_fuse_psv.mojo`, mutants in `bench/check-fuse-mutants.sh` |
| be00236 | fix: float64 masses for the entropy; `amar_logit_softcap` |
| 79e8f0e | item 10 DoLa, capture harness modes, cost.sh, psv-select.sh |
| df147c6 | item 29 gemma4 sampling, `bench/gemma4-serve.sh`, profile |
| cfbbc4f | receipts, goldens, done-word patch |

T4 committed fa6ed8d between the design commit and a422faf, so mine is the first commit of T1, not of the lane.

## Done checks (command and result)

All GPU jobs under `gpu-wait run ... --vram G --mem M`, `BARO_TMAX` 16384, receipts in `exchange/receipts/features/sample/`.
Request lengths are fixed N = 64 ids compared id by id (the `bench/min16k.sh` exemption); HTTP requests carry `max_tokens` 16000.

| # | Check | Result |
|---|---|---|
| 1 | `.work/feat/sample/test_logit_shape` (12 real decode rows of the q4 pack + 2 synthetic, `bench/feat/sample/mkrows.sh`) | `PASS: logit_shape and samplers match the oracles on 12 real rows and 2 synthetic rows; known-bad cases rejected; xtc fired 39 held 73` (`test_logit_shape.log`) |
| 1 | `.work/feat/sample/test_fuse_psv` | `PASS`: bias within 1.8e-6 normalised, mean 0.002, variance 1.0001, six vote cases (`test_fuse_psv.log`) |
| 1 | `bench/check-fuse-mutants.sh` | `PASS fuse-psv-mutants: shipped build passes, 3/3 planted psv bugs caught` (and the old q4x 3/3) (`check-fuse-mutants.log`) |
| 1 | `.work/feat/sample/test_serve_proto` | `PASS` (absent, armed, 16 bad values naming their key, 257 pairs refused) |
| 2 | `bench/feat/sample/check.sh engine-shape engine-base .work/engine-pack-q4 OUT` | `PASS stage=bias changed=20/20 shape=bias`, `dry 19/20`, `sigma 19/20`, `typical 20/20`, `xtc 20/20`, `dyn 20/20`, `dola 20/20 shape=24`, `bias-greedy 20/20`, `dola-layer8 20/20`; `PASS dola-layer-read 20/20`; `PASS dola-alpha0: greedy ids equal gctrl on 20/20`; `PASS inert: 20/20 ids and path equal to base 652dcfd` (60 of 60 request pairs; sampled, greedy and every-field-off arms) (`check.log`) |
| 3 | `bench/gemma4-serve.sh` (real HTTP POST to baro-serve, lane gemma4 engine, tee capture of the engine line) | `PASS A1` (temperature 0 twice same text), `PASS A2 temperature 0 over HTTP: 32 ids equal the one-shot BARO_GEN path`, `PASS B1` same seed twice, `PASS B2` seeds 11 and 12 differ, `PASS C refusals: 23/23`, `PASS gemma4-serve` (`gemma4-serve.log`) |
| 3 | `bench/gemma4-tok-parity.sh GGUF /home/mario/Models/llama.cpp/build/bin` | `PASS gemma4-tok-parity: 23/23` |
| 3 | `bench/gemma4-layers.sh` | UNVERIFIED (see below); substitute `bench/feat/sample/g4-layers-same.sh`: `PASS g4-layers-same: 160419840 bytes of layer dumps byte-equal between the lane engine and 652dcfd` |
| 4 | `git log` first T1 commit; wavewait | W-3 and fields are a422faf. Goldens `bench/ww-golden/amar_logit_shape.json`, `amar_logit_add.json` (see wavewait section for the fuse kernels) |

The shape check ran on a snapshot build (`.work/feat/sample/bt`, HEAD plus my working files plus the done-word print of
`bench/feat/sample/engine-done-words.patch`), because the print lives in `serve/engine.mojo` (not mine). Until the engine
owner applies the patch, `check.sh` on a plain HEAD build fails every stage on the shape word (that is the intended read-back).

## Cost per generated token (measured, same job, `cost.sh`, prereg predictions in brackets)

Control median 9.50 ms/token sampled (T 0.7, full-vocab sampler), 7.11 ms/token greedy (megakernel).

| Stage | Measured | Predicted | Read |
|---|---|---|---|
| bias | +0.009 | < 0.03 | hit |
| dry | +0.016 | 0.15 to 0.6 | below the range: the serve loop already syncs per token, so the tail copy is free |
| sigma | -2.119 | 0.10 to 0.30 | net of a cheaper sampler: the removed tail shrinks the sampler's cut work by more than the stage costs |
| typical | -1.669 | 0.30 to 0.90 | same |
| xtc | +0.480 | 0.10 to 0.30 | miss, optimisation lead: stats and count passes could be fused |
| dyn | +0.185 | 0.10 to 0.30 | hit |
| dola (sampled) | +3.026 | 0.8 to 1.6 | MISS by 2x. alpha 0 greedy +3.032 (it also loses the megakernel). Lead: the m = 2 head GEMM instead of two m = 1 GEMVs, and the fuse launch; not optimised in this lane |
| bias greedy | +0.013 | | |

The sigma and typical rows are not a speed-up of the stages: the control's sampler pays for 248k valid tokens, the armed one for few.
No claim beyond the table; no bar.

## wavewait

12th warm dispatch, 192 workgroups so the traced WGP gets work (`bench/feat/sample/ww.sh`, harness modes `LS_WW=1`, `FP_WW=1`
of the two test binaries). `amar_logit_shape`: 32 waves, 95.2 M cycles, mem 39 percent, valu dep 25, barrier 24; the walk
reported 24 mismatching packets (class `i` at an `s_cbranch_execz`, out of about 150k), so the golden was taken with
`WW_ALLOW_MISM=1` and its rows are a lead, not a verdict. `amar_logit_add`: 8 waves, 65 k cycles. Fuse kernels: see the end.

## Fields and knobs added

All request fields are `SampleParams` members, set only through `default_sample_params`, parsed in `_parse_shape_fields`
(`serve/serve_proto.mojo`); a bad value returns an error line naming the key. Read in `shape_step` (`serve/window.mojo`) unless noted.

| Field | Default | Range | Read in |
|---|---|---|---|
| `logit_bias` | none | <= 256 pairs [id, bias], bias -100..100, <= -100 bans | `shape_step` merge, `amar_logit_add` |
| `typical_p` | 1.0 (off) | (0, 1] | `amar_logit_shape` |
| `top_n_sigma` | 0 (off) | >= 0 | `amar_logit_shape` |
| `dynatemp_range` | 0 (off, and off at temperature <= 0) | >= 0 | `amar_logit_shape` |
| `dynatemp_exponent` | 1.0 | > 0 | `amar_logit_shape` |
| `dry_multiplier` | 0 (off) | >= 0 | `dry_pairs` |
| `dry_base` | 1.75 | >= 1 | `dry_pairs` |
| `dry_allowed_length` | 2 | >= 1 | `dry_pairs` |
| `dry_penalty_last_n` | -1 (whole request, window cap 4096) | >= -1, values above 4096 clamp | `shape_step` |
| `dry_sequence_breakers` | `["\n", ":", "\"", "*"]` | <= 16 strings of <= 16 bytes, JSON escapes incl. `\uXXXX` | `shape_step` (token bytes from the pack vocab, substring test) |
| `xtc_probability` / `xtc_threshold` | 0 (off) / 0.1 | 0..1 / 0..0.5 | `amar_logit_shape` |
| `psv_scale` / `psv_seed` | 0 (off) / 0 | >= 0 / non-negative int | `fuse_rows_step` (`serve/rows.mojo`), `amar_fuse_bias` |
| `fuse_mode` | 0 | now 0..4, 4 = vote | `fuse_rows_step`, `amar_fuse_vote` |
| `dola_layer` / `dola_alpha` / `dola_beta` | -1 (off) / 1.0 / 0.1 | >= -1 (>= N_LAYERS - 1 raises at the first step) / >= 0 / (0, 1) | `step_window` |

Env and -D: no new engine env name. `shape_step` reads the existing `BARO_PACK` (vocab for DRY breakers). Test-only:
`LS_SYNTH_OK`, `LS_WW`, `FP_WW`, compile define `FUSE_PSV_MUTANT` (not a runtime knob).

Behaviour notes for the settings help: shaping runs before the fused sampler, so typical_p and XTC act before top_k and
top_p (llama.cpp acts after top_k); dynatemp scales the row by T / Td, so top_p and min_p of the sampler see the scaled row;
a DRY penalty of 100 or more bans; `fuse_mode` 4 and `psv_*` apply only to members of a fuse group on the BARO_SEQS path
and a shaped or DoLa request must run with `spec` off. The vote is `amar_fuse_vote`, a kernel of its own and not a mode
of `amar_fuse_rows` (deviation from the design text: that kernel's threads read row 0 at the candidates while others
overwrite it, a race).

## Needs (files of others)

1. `serve/engine.mojo` (T2): apply `bench/feat/sample/engine-done-words.patch` (done words `"shape":"..."` from
   `wst.shape.ran` via `shape_word`, `"dola":L` from `wst.shape.dola_ran`). For the BARO_SEQS path add `"psv":1` when the request has `psv_scale > 0`
   and a fuse group (the rows step has no state to carry it).
2. `serve/engine.mojo` (T2): `spec = False` for a request with a shaping key or `dola_layer >= 0` (design T2 hook a); refuse shaping keys and
   `dola_layer` in `pair_admit` (hook c). `psv_*` and `fuse_mode` 4 are served on that path.
3. `run-tests.sh` (T5): rows for `serve/test_serve_proto`, `kernels/test_logit_shape` (needs `bench/feat/sample/mkrows.sh` rows),
   `kernels/test_fuse_psv`.
4. `bench/fixtures.tsv` (not owned): a row for `.work/feat/sample/rows/*.bin` (rebuild line `bench/feat/sample/mkrows.sh`).
5. `docs/KERNELS.md` (T5, generated): `amar_logit_add`, `amar_logit_shape`, `amar_logit_softcap` (`kernels/logit_shape.mojo`), `amar_fuse_bias`,
   `amar_fuse_vote` (`kernels/fuse.mojo`).
6. `docs/settings.toml` (T5): `fuse_mode` max 4; `dola_layer` upper bound is model dependent (N_LAYERS - 2, raised by the engine).
7. `tools/baro` (lane easy): a gemma4 route for `profiles/gemma4-e2b.toml` (launch is by hand today).
8. `serve/target/release/baro-serve` is a link to the primary's 30 Nov build: a lane-built `baro-serve` (T4) is needed before the
   HTTP path forwards the new fields to the dense engine.

## UNVERIFIED, and what is missing

- DoLa early-logits row against a host oracle on the dumped layer row: needs a host q8 head oracle (final norm + head weights of the pack); not written. Verified instead: alpha 0 greedy ids equal the base 20 of 20, layers 8 and 24 differ 20 of 20, the stage changes 20 of 20 sampled outputs.
- `amar_fuse_bias` and `amar_fuse_vote` through the engine (BARO_SEQS rows step): `rows.mojo` compiles in the dense engine but no SEQ_CAP >= 8 engine was built or run; kernels are verified by `test_fuse_psv` only.
- `bench/feat/sample/psv-select.sh`: written, `bash -n` clean, never run. Needs a BARO_SEQ_CAP >= 8 engine build, a baro-serve that forwards `psv_scale` / `psv_seed` (T4's build), `.work/fusion-score`, and the gsm8k file. No quality number exists for PSV.
- `bench/gemma4-layers.sh` (cosine against llama.cpp): the patched `llama-debug` (`LLAMA_DUMP_DIR`) is not on this box (`.work/gemma4/llama-dump` is gone; the two llama.cpp trees on disk have no such patch, and `Models/llama.cpp` cannot create a context for the GGUF). The byte-equal check against 652dcfd shows `step()` unchanged, it does not re-prove the 0.9999 bar. `bench/gemma4-chat.sh` was not run (needs `.work/baro-chat` and the same llama dump build); `gemma4-serve.sh` covers the HTTP chat path.
- Gemma 3, Mistral, Phi-4: no weights on disk, skipped by the no-download rule.
- The `"psv":1` done word and the MoE launch path (dense only was built and run).
- Real rows for `test_logit_shape` are the dense q4 pack's; no MoE rows.
- `serve/test_samplers` for the host window update across steps (token mirror, breaker cache) is exercised only through the engine arm `dry`, whose penalties changed 19 of 20 outputs; the mirror's incremental copy has no isolated test.

## Mistakes (what broke -> rule)

- Fixed-point masses floor each token to 2^-40; 248k tail tokens biased the entropy by 2.5e-6 and put dynatemp Td 2.4e-4 off the float64 oracle on a peaked row -> use the fixed point only where an order-independent exact cut needs it; statistics (entropy, mean logit) sum float32 exps in float64.
- A host test expected a DRY penalty to add a new entry when its token was already in the bias list -> merge tests state the key overlap they use.
- `std.math` `tanh` and f64 `warp.sum` compile for gfx1100 here; the first build of each is the check, not an assumption.
- A one-workgroup kernel cannot be traced at WGP 3 by itself: the capture harness launches 192 copies (rows) so the traced WGP gets work.
- `gpu-wait` queue waits of 15 to 25 minutes per job (RAM and VRAM held by other lanes) dominate wall time: queue every job as early as its binary exists.
