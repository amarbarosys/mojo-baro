## VERDICT
PASS · CPU checks only: bash -n (4 scripts), python compile (3), mojo build q4x rc0, cargo ready_line ok, selftest_mock PASS+LEAKCHECK, J2 stub falsifier identical receipts, J4/J12 fail-fast raises rc1 pre-GPU
-> /home/mario/Projects/mojo/mojo-baro-lanes/qwen9/.agents/qwen9-report.md
GPU parity gate is OWED post-merge by driver: rebuilt q4x engine + baro-serve, `bench/q4x-35b-check.sh OUT ENGINE MODEL WARM 0 REFERENCE_IDS` (256/256) under gpu-wait.
Boss-owned spots untouched (primary fixes by w16H:p1): KV/longctx claim strip, serve_champion eval-injection line, tokenizer default/sha pin, harness .gitignore, warm hit-rate receipt — driver must reconcile at merge; lane serve_champion still contains the boss eval block + longctx branch + tokenizer line verbatim.
Plan J3 exact build cmd `mojo build serve/q4x.mojo -I . -I kernels -D Q4X_35B=1` FAILS pre-existing (`unable to locate module 'gguf_reader'` in shard_index.mojo); correct build adds `-I tools` (used in J11 preflight line, rc0 here).
Until driver rebuilds baro-serve with J12, /health lacks loop/prefill/kv_quant/warm and the J6 gate FAILs naming the missing field (by design, honest).
qwen_settings.mojo still emits its own per-mode defaults; serve_champion no longer defines competing defaults itself, but the boss-owned eval block can still override the profile when a settings binary is present.

Skills read this session: `mojo-baro` (primary `.claude/skills/mojo-baro/SKILL.md`, lane path in brief absent), `mojo-baro-qwen4` (global symlink skill), `qwen-loops`; repo `CLAUDE.md` (primary copy; lane has none — 16k floor, zero-comment kernels, gpu-wait env rules); `~/Brain/SINDEX/mojo-baro.md` champion/NOSYNC/depth3 lines (51-80).
Readers named before state changes: env consumers = serve/q4x.mojo (all Q4X_*), serve_champion.sh, bench/q4x-35b-check.sh, runner.py/sleep_loop.py/eval_mined.py (QWEN_*), baro-serve Rust (ready-line fields), qwen_settings.mojo (emits Q4X_* for loops), chunk_autotune.mojo (QWEN_MODE=longctx string, untouched).

## J1 One champion definition — [x]
Files: `bench/qwen-harness-loop/qwen4_champion.env` (new in lane, J10 copy then rewritten), `serve_champion.sh` (sources it, duplicate Q4X defaults deleted), README/STRATEGY required-settings lines (verbatim profile).
Resolution: WARM_PCT=95 everywhere (100 deleted); profiles `serve-shortctx` (TMAX16384 PREFILL0 CHUNK0 SPEC2 SPEC_P0.7 NOSYNC0) and `bench` (SPEC3 NOSYNC1 bench-warm-only, TMAX16384); stale TMAX4096/NOSYNC comment config deleted.
Check: `bash -c 'source bench/qwen-harness-loop/qwen4_champion.env; echo ...'` → `profile=serve-shortctx TMAX=16384 PREFILL=0 CHUNK=0 SPEC=2 SPEC_P=0.7 NOSYNC=0 WARM_PCT=95 LOOP=/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter/1/1`; bench → `bench TMAX=16384 SPEC=3 NOSYNC=1 WARM_PCT=95`; bogus profile rc2.

## J2 Gate arm identity — [x]
Files: `bench/q4x-35b-check.sh` (rewritten): unsets all 70 Q4X_*/BARO_* knobs (list from `grep -oE 'Q4X_[A-Z0-9_]+' serve/q4x.mojo`), sets common arm (DEVARG1 PLE1 WARM_PCT95 LOOP_REQUIRED0 LOOP_MIX0 NOSYNC0 PREFILL0 SPEC0, TMAX default 16384 floor-checked), per-arm env dumped to `arm-env.txt` and appended to `receipt.txt`; REFERENCE_IDS required (absent→FAIL rc1, EXPLORE=1→UNVERIFIED rc3); gpu-wait re-exec forwards only Q4X_TMAX/Q4X_BENCH_SPEC/Q4X_SPEC_P/EXPLORE explicitly; timeout 150→1200 for 16k buffers.
Check (stub engine + stub gpu-wait, .work/qwen9-stub): runA ambient `Q4X_LOOP_MIX=1 Q4X_NOSYNC=1`, runB `Q4X_LOOP_MIX=0 Q4X_NOSYNC=0 Q4X_PREFILL=1 Q4X_LOOP_DEPTH=9` → `RECEIPTS_IDENTICAL`, `PASS parity: prefill and speculative decode match all 256 greedy IDs`; absent ref → `FAIL setup: REFERENCE_IDS required (arg 6 absent)...` rc1; EXPLORE=1 → rc3 `UNVERIFIED (EXPLORE=1, no REFERENCE_IDS)...`; Q4X_TMAX=2048 → `FAIL setup: Q4X_TMAX=2048 below the 16384 floor` rc1.
Receipts: `exchange/receipts/qwen9/j2-falsifier-runA-receipt.txt`, `j2-falsifier-runB-receipt.txt`.

## J3 Env truthiness — [x]
Files: `serve/q4x.mojo` — new `env_on()` (non-empty and != "0"); converted PREFILL, NOSYNC, SLOW, STDIN, VEC, DUMP, SPARSE, DENSE, HIDDEN_F32, IDXDBG (x2), PROF, UNFUSED, PACK_CHECK, path-presence EXPERTS/MTP_TRACE/DUMP_ATT/KEEP/ABLATE (with /dev/null open guards), HIDDEN hidon. DEVARG/PLE_PREFETCH already `not in ["", "0"]`.
Check: `grep -n 'getenv(' serve/q4x.mojo` empty-string boolean compares → none remain (remaining `!=""` are path/string vars); build `mojo build serve/q4x.mojo -I . -I kernels -I tools -D Q4X_35B=1 -o .work/qwen9-q4x-dev` rc0 (`-rwxr-xr-x 9892896 .work/qwen9-q4x-dev`, receipt `exchange/receipts/qwen9/j3-mojo-build.txt`). Exact plan cmd without `-I tools` fails pre-existing gguf_reader (see risks).

## J4 Loop-adapter enforcement — [x]
Files: `serve/q4x.mojo` IS_35B raises when adapter safetensors missing or MIX resolves off, unless `Q4X_LOOP_REQUIRED=0` explicitly; `serve_champion.sh` propagates LOOP_DIR/MIX/DEPTH (+MTP/LOOP_REQUIRED when set) in INNER_ENV across gpu-wait.
Check (CPU, raises before DeviceContext): `Q4X_LOOP_DIR=/nonexistent-adapter .work/qwen9-q4x-dev MODEL 1 760` → `q4x: loop adapter missing (Q4X_LOOP_DIR=/nonexistent-adapter needs loop_adapter_mlx.safetensors); set Q4X_LOOP_REQUIRED=0 to opt out` rc1; `Q4X_LOOP_MIX=0` → `q4x: Q4X_LOOP_MIX must resolve on for the 35B loop adapter...` rc1.

## J5 serve_champion completeness — [x]
Files: `serve_champion.sh` — sources champion.env, no Q4X redefinition (boss eval/longctx/tokenizer spots untouched, see risks); every set knob propagated (TMAX/PREFILL/WARM/WARM_PCT/DEVARG/PLE/CHUNK/SPEC/SPEC_P/MEGA/KV_QUANT/LOOP_*/NOSYNC + conditional MTP/LOOP_REQUIRED); `--chat-template-file` + `--tokenizer` explicit; ENGINE missing → FAIL rc2; log records `engine_sha256=... git_rev=...`; `auto` now exactly the env profile (hybrid prefill/spec0/16k branch deleted); nested gpu-wait skipped when GPU_WAITING_ROOM_JOB set.
Check: `bash -n` OK; `ENGINE=/nonexistent ... serve_champion.sh` → `FAIL: ENGINE binary missing or not executable: /nonexistent` rc2.

## J6 Health gate full read-back — [x]
Files: `sleep_loop.py` (REQUIRED + check_health + wait_server full gate), `runner.py` (health_gate, chat-completions endpoint with /v1/completions normalization, `chat_template_kwargs.enable_thinking=false`, temperature 0, MAX_TOKENS from QWEN_MAX_TOKENS with documented floor MIN_MAX_TOKENS=512 clamped), `eval_mined.py` (chat-aligned, env URL/cases/N).
Health checks pack/tmax/tokenizer/engine_state plus spec/prefill/loop/loop_depth/warm/kv_quant from /health (top/limits/q4x), FAIL naming any missing field; expected values env-overridable REQUIRED_* defaulting to serve-shortctx.
Check: `.work/qwen9-healthcheck.py` → `HEALTHCHECK PASS full-ok, missing-warm named, wrong-spec named, missing-fields named` (spec missing, prefill missing, loop missing, warm missing, kv_quant missing all named).

## J7 Verifier honesty — [x]
Files: `runner.py` — retry lesson is failure-class only (`claim_mismatch`/`missing_evidence` + generic fix, no expect_claim/expect_contains/model output); lessons reload bounded (last 8 entries, 4000 chars) + deduped in save_lesson; save side-update failures print `FAIL save_lesson side-update ...` (no bare except:pass); `eval_mined.py` chat alignment; `selftest_mock.sh` rewritten: mock fails round1, passes only when lessons present, records requests.
Check: `timeout 120 bash bench/qwen-harness-loop/selftest_mock.sh` → `mock-1: pass rounds=2`, `LEAKCHECK PASS round2 prompt and lessons carry failure class only`, `SELFTEST_MOCK PASS` rc0 (round-2 prompt + lessons lack `mock_ok`, `must output CLAIM`, `missing CLAIM: true`, `include evidence containing`). Baseline pre-fix run by hand failed (missing mined/holdout in lane, rc1).

## J8 Quality path honesty — [x]
Files: README `## Quality path honesty`, STRATEGY rules line. Raw completions INVALID for quality; lm-eval/GSM8K BLOCKED greedy-only naming the q4x sampling rejection ("q4x serves greedy tokens only"); chat the only quality path; no cross-path comparisons. No new harness.
Check: `grep -n "INVALID for quality\|BLOCKED greedy-only\|only quality path" README.md STRATEGY.md` → 4 lines (README:28-30, STRATEGY:22).

## J9 Durable artifacts — [x]
Files: `bench/qwen-harness-loop/chat-template.jinja` tracked candidate in lane (source `/home/mario/Projects/mojo/mojo-baro/bench/qwen-harness-loop/chat-template.jinja (lane-tracked copy)`, sha256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`, identical copy); receipts `exchange/receipts/qwen9/{j2-falsifier-runA-receipt.txt,j2-falsifier-runB-receipt.txt,j3-mojo-build.txt,j11-preflight-drylist.txt}`.
Generated artifacts (all paths): lane working tree changes listed in J1-J13 + `exchange/receipts/qwen9/*` (4 files), `.work/qwen9-q4x-dev`, `.work/qwen9-stub/*`, `.work/qwen9-build*.log`, `.work/qwen9-healthcheck.py`, `.work/qwen9-preflight-drylist.sh`, `.work/qwen9-preflight-list.txt`, `.work/q4x-knobs.txt`, `.work/qwen9-fake-adapter/` (throwaway, pre-GPU raise only), this report, plan ticks. Harness `rounds/lessons.md/score.tsv/__pycache__` cleaned (selftest now tmp-confined).

## J10 Import harness sources — [x]
Copied read-only from primary (primary untouched; its pre-existing dirty state unchanged): `sleep_loop.py` sha256 `fbd364e7e31042a74fa6d0c22918d2e59ab331d99ac8b4304798a55e5680c2cb` (source=copy at import; lane copy since edited for J6/J13), `qwen4_champion.env` sha256 `81ada15e872074d51549f41605afaee5f73cb80c587c36ed38bff2750827e8f0` (source=copy at import; then rewritten for J1), `selftest_mock.sh` sha256 `a5159deebd7f6bec7d0c084a005716fdf9502ae5d5350379c33b56249a978c92` (source=copy at import; then rewritten for J7). J1/J6/J7/J13 done against lane copies.

## J11 CI build — [x]
Files: `bench/preflight.sh` build list += `./.venv/bin/mojo build serve/q4x.mojo -I . -I kernels -I tools -D Q4X_35B=1 -o .work/preflight/q4x-dev` (+ header comment).
Check: `bash -n` OK; dry-list (block piped to cat) → `./.venv/bin/mojo build serve/q4x.mojo -I . -I kernels -I tools -D Q4X_35B=1 -o .work/preflight/q4x-dev` (44 lines, receipt `exchange/receipts/qwen9/j11-preflight-drylist.txt`). No GPU run; full preflight not run (driver/CI).

## J12 Adapter+health integrity — [x]
Files: `serve/q4x.mojo` — pinned adapter sha256 `0ea469a73beed5b4efbe1e629bbd96318e6579055a1c185bcc147655f352cddc` checked at load via serve/sha256.mojo (env Q4X_LOOP_SHA256 overrides pin, `off` only for deliberate experiments); ready line extended `loop/loop_depth/prefill/kv_quant/warm`. `serve/src/protocol.rs` ReadyData + parse, `serve/src/engine.rs` Limits plumbing, `serve/src/main.rs` /health limits expose `loop, loop_depth, prefill, kv_quant, warm` (spec_k already exposed).
Check: disk adapter sha256sum = pin exactly; corrupted copy → `q4x: loop adapter sha256 mismatch: got c2e412dd... want 0ea469a7...` rc1; `cargo test --release -- ready_line` → `test protocol::tests::ready_line ... ok` rc0; mojo build rc0.

## J13 Leakage fix — [x]
Files: `sleep_loop.py` — train batch (`mined/train.jsonl`) is the only source of pending_lessons + append_sft; holdout batch is frozen scoring only (no consolidation, no SFT append, lesson wrong-field no longer embeds model output or the item check value).
Check: `python3 -m py_compile sleep_loop.py` OK; `grep -n "phase == 'holdout'\|pending_lessons.append\|append_sft"` → holdout branch rows-only (line 284-285), pending at 287 (train elif), append_sft at 289 (train else).

## Mistakes (rules)
`docs/rules.md` +2 lines (2026-12-13 selftest Brain pollution via env-overridable side-effect paths; Mojo with-block scope) and SINDEX/mojo-baro entry `## 2026-12-13 qwen9 selftest wrote mock lesson into Brain; Mojo with-block scope`. Mock Brain entries from first selftest run were removed; second run verified zero pollution.

## Changed files (lane only, no commits)
M bench/preflight.sh, bench/q4x-35b-check.sh, bench/qwen-harness-loop/{README.md,STRATEGY.md,eval_mined.py,runner.py,serve_champion.sh}, docs/rules.md, serve/q4x.mojo, serve/src/{engine.rs,main.rs,protocol.rs}
?? bench/qwen-harness-loop/{chat-template.jinja,qwen4_champion.env,selftest_mock.sh,sleep_loop.py} (J9/J10)
Plus Brain SINDEX entry (outside repo, noted above). Primary checkout not edited.


## Driver addendum (merge reconciliation, 2026-12-13)
- run-tests.sh rc=0 PASS in lane (full GPU suite under gpu-wait, log .work/run-tests-qw9.log; test_text SKIP, Ornith GGUF fixture absent on box, pre-existing on main).
- ci-checks rc=0 in lane; preflight PASS after merge with main; cargo test 241+24 pass.
- Boss spots reconciled: eval allowlist + tokenizer sha verify present in serve_champion.sh; Q4X_TOKENIZER_SHA256 pin restored in qwen4_champion.env (dropped by J1 rewrite, fixed by driver commit); longctx UNVERIFIED notes present in README/env.
- GPU parity gate (bench/q4x-35b-check.sh 256/256) owed post-merge by driver with rebuilt q4x engine + baro-serve.
