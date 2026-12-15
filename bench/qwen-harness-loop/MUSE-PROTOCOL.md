# Muse protocol (beat llama.cpp, measured)

Muse-Glimmer-30B-Esper4 (`muse-glimmer`, dense 30B, 52 layers, H=6656) on mojo-baro.
This protocol mirrors the qwen4 champion system (`qwen4_champion.env` + `serve_champion.sh` +
`enforce_qwen_gate.sh` + sleep/runner loops): one env file is the single truth, the launcher
refuses broken settings, loops read arm identity back from the running server, and a new best
setting restarts the whole stack (serve -> gate -> loop -> bench receipt) before it counts.

## 0. Single source of truth

- Settings: `bench/qwen-harness-loop/muse_champion.env`
- Protocol (this file): `bench/qwen-harness-loop/MUSE-PROTOCOL.md`
- System prompt (skillopted): `~/Brain/mojo/mojo-baro/muse-system-prompt.md`
- Sleep memory: `bench/qwen-harness-loop/muse_lessons.md` (+ `.best.md`)
- Cases/score: `cases_muse.jsonl`, `muse_score.tsv`
- Qwen reference: `~/Brain/protocols/qwen-agent/README.md`, `bench/qwen-harness-loop/lessons.md`
- Brainnet nervous system (coordination standard): `~/iTools/brain-net/brain-net` (signals+state+claims). No herdr payload for muse coordination; agents read state/claim before work and emit sense/pain/reward/release. Online sync opt-in: `BRAIN_NET_SYNC_URL/NET/SECRET` (+ `_INSECURE=1`) makes `muse_loop.sh` sync before claim and after reward/pain/release (HTTPS smoke-verified).

If facts conflict, fix the source of truth here/env/prompt first, then rerun gate.

## 1. Only entry points

| step | command |
|---|---|
| settings truth | `source bench/qwen-harness-loop/muse_champion.env` |
| preflight gate | `bash bench/qwen-harness-loop/enforce_muse_gate.sh` |
| serve (best verified) | `bash bench/qwen-harness-loop/serve_muse.sh` (port 8095) |
| consolidation loop | `bash bench/qwen-harness-loop/muse_loop.sh` |
| speed receipt | `bash bench/muse-glimmer-speed.sh` |
| kernel stalls | `WW_PROMPT=$PWD/.work/muse-glimmer/chat-parity2/prompt.ids bash bench/ww.sh gemv .work/muse-glimmer/engine .work/muse-glimmer-pack .work/muse-glimmer/ww-decode MUSE_DFLASH=0` |

Anything else (one-off serve scripts, hand flags) is a weak loop: deleted or refused by the gate.

## 2. Profiles (measured 2026-12-14, 7900 XTX, 68-tok prompt, 256 greedy)

| profile | engine | decode | prompt | status |
|---|---|---:|---:|---|
| `serve` (DEFAULT) | native `engine-kv8-64k` + DFlash2 (`muse-glimmer-pack-64k`) | 39.5 tok/s | 8K 25.2s | native champion (acc 179/1136=15.8% after 2026-12-14 row-tile fix; plain 31.4 tok/s) |
| `llama-serve` | llama.cpp + DFlash2-Q8_0 (`n_max=15`) | 67.0 tok/s | 347 tok/s | target to beat (`.work/muse-glimmer/bench-256/receipt.txt`, acc 175/1183) |
| `mojo-bench` | native `serve/muse_glimmer.mojo`, plain | 31.5 tok/s | 156 tok/s | parity 63/64 known; NOT yet beats llama base (40.5 / 383) |
| `mojo-dflash-bench` | native + DFlash2 NB=16 | 39.5 tok/s | 153 tok/s | bench-only arm (requires `MUSE_ALLOW_BROKEN_DFLASH=1`; `serve` runs DFlash2 by default) |

Native mojo numbers: `.work/muse-glimmer/bench-256b/mojo-{plain,dflash}.log` (engine sha 372cc000, 2026-12-14 07:43).
Sampling server defaults from `generation_config.json`: temp 1.0, top_p 0.95, top_k 64 (in `muse_champion.env`).
Floors: `MUSE_TMAX >= 16384` always; gate requests `max_tokens=16000` (EOS stops early).

## 3. Read-back (no receipt, no arm)

- Launcher prints one `muse serve:` champion line (profile, engine, tmax, dflash, shas, git rev) to `.work/muse-serve.log` before exec.
- Loops call `enforce_muse_gate.sh` first, then read `/health` (+ `/props` on llama.cpp) from the RUNNING server and refuse on identity mismatch (pack/model, tmax, tokenizer).
- Speed numbers come from `bench/muse-glimmer-speed.sh` receipts only; same-stint interleaved arms, 20-prompt median for claims (bench-gates rules).

## 4. Loops (qwen carry-over, best champion loop)

Single source of truth: this file + `muse_champion.env` + `~/Brain/mojo/mojo-baro/muse-system-prompt.md` + `muse_lessons.md`.

- Fast deep consolidation sleep (`muse_sleep_loop.py`, default MUSE_ROUNDS=5): case -> verify (check token) -> on wrong, append a lesson to `muse_lessons.md`, inject bounded lesson tail into system prompt, retry ONCE same round. Score per round to `muse_score.tsv`; best score snapshots `muse_lessons.best.md`. Twin of qwen `sleep_loop.py`+`runner.py` (Mojo port: `muse_sleep_loop.mojo`).
- Cases: `cases_muse.jsonl` (deterministic, temp=0, `reasoning_strength=low`). Deep set: `cases_muse_sleep.jsonl`.
- Mandatory start: `enforce_muse_gate.sh` (settings read-back gate) then `muse_loop.sh` (exports skillopted MUSE_SYSTEM_PROMPT). Never run ad-hoc.
- MCP/iTools standard (muse agent): codebase-memory, coios-hub, amarbaro-devtools, toolscript, code-atlas, agentmodder — same parity as qwen. mojo-bench profile serves through baro-serve (MCP tool surface); llama serve profile has no baro MCP front — use mojo-bench/omp agent pane for tool-loop work.
- Brainnet mandatory: `brain-ask --brief` before theory/memory/decision; `coios-hub recall` when prior art matters; state prior verdict or "none". Loop injects brainnet brief at start (MUSE_BRAINNET=1 default).
- Anti-stuck: bounded timeout (MUSE_TIMEOUT), bounded rounds, no unbounded waits; on 2x expected duration check /health once then stop+restart. Every run leaves a score line.

### Consolidation sleep standard (fast, optimized, deep)
- Wrong -> failure class lesson (no expected-answer leak) -> inject -> retry once same round.
- Keep lessons short, evidence-backed, portable when possible. Best snapshot preserved.
- Deep pass: run 5+ rounds or until all pass; refresh score; promote stable lessons to `muse_lessons.best.md` and record in SINDEX.
- Transfer from qwen4 sleep: distill only portable rules (verify-first, read-back, anti-stuck, false-fix guard, scope discipline). Qwen kernel-specific facts stay qwen-only unless re-validated on muse. Mark transferred seeds `source=qwen4-sleep transferred-unverified` until muse run passes.

## 5. Wavewait (kernel work standard)

Capture before/after every kernel edit (`bench/ww.sh`, SQTT, warm iteration); judge by `diff`, lock wins as goldens under `.work/muse-glimmer/`.
Baseline capture 2026-12-14 (`.work/muse-glimmer/ww-decode/`, mism=0, spill=0): splitk GEMV dispatch 7329 = 57.7% `waitcnt vmcnt` (mem), 18.9% barrier, 14.3% valu. App ranking: LM-head `amar_gemv_kq_SIMD...` dispatch = 45.9M cycles / 1050 waves (largest), gateup 7.4M, splitk rows 5.5M/3.7M. Decode gap to roofline: 17 GB weights at 31.5 tok/s = ~545 GB/s effective vs 960 GB/s peak.

## 6. New-best procedure (restart-on-win)

1. Kernel/setting change in a lane or the primary tree; build receipt (VGPR/spill) before GPU.
2. `bench/ww.sh` capture + diff names the stall change.
3. Same-stint interleaved A/B (`bench/muse-glimmer-speed.sh` shape) on the real pack; parity/teacher-forced gate where identity applies.
4. On a verified win: update `muse_champion.env` + this table + profile toml in the SAME commit, restart serve from the launcher, re-run `muse_loop.sh` green. A setting that was not restarted and re-read-back does not exist.

## 7. Forbidden / deleted

- Native DFlash2 as default (broken arm above) — gate + launcher refuse without the ALLOW flag.
- `.work/muse-glimmer/ask_muse.sh` (temp 0.6, no read-back) — deleted 2026-12-14; gate fails if it reappears.
- `MUSE_TMAX < 16384`, stale engine binary (older than `muse_glimmer.mojo`/`mg_ops.mojo`/`gemv_kq.mojo`/`dflash.mojo`), unstated sampling, hand-rolled llama flags bypassing `serve_muse.sh`.
- mmproj vision alongside Q4_K_M + draft (23.4 GB > 22 GB budget): text/coding profile drops `--mmproj`.

## 8. Open kernel fronts (takeover findings 2026-12-14, agy quota-closed)

Receipts: `.work/muse-glimmer/takeover/` (logs) + `bench-256b/` + agy `ww-head-s{1,2}/`, `ww-verify/`, `dflash_hist_256.log`. Parity now 64/64 water + 32/32 chat forced.

1. **Verify cost — coal is 80% of GPU kernel time at ~266 GB/s effective** (plain GEMV 536 GB/s). Refuted with receipts: rows kernel (`BARO_NO_COAL=1`: verify 22.9s vs coal 8.9s), coal WV∈{2,8} (`BARO_COAL_WV`: 22.5/24.1 vs WV4 25.5 tok/s — WV4 already optimal). Remaining lever: coal LDS-staging redesign for m=16 (wavewait ww-verify: lds queue 27%, lgkmcnt 18%), not launch tuning.
2. **Acceptance 6.3% vs llama 14.8% tokens.** Refuted: anchor/tap offset (trace: win1==pred0 54%, off-by-one/echo 0/26), selector lattice/walk/softcap/conv-taps/gate-input (all match `dflash.cpp`+`dflash2.cpp`; GGUF constants verified: conv k=2/g=16, rank 256, topk 16, eps 1e-5, taps [2,14,26,38,50] 1-based). Teacher-forced per-row draft accuracy: row1 60%, row2 31%, row3 17% — smooth draft-quality/numeric decay. Remaining levers: inject/draft numeric fidelity (bf16 taps + q8dot skinny vs llama f32 graph), per-chunk `synchronize()` in `inject()`.
3. **LM head:** splitk S2 rejected (barrier 53%, 30.1 vs 31.7 tok/s, agy ww-head-s2); S1 default in `head()` (`BARO_HEAD_S2=1` opt-in only).

Env-gated instruments kept for the next lane: `BARO_DF_TRACE=1` (per-round win/pred), `BARO_DF_DEBUG=1` (draft stage NaNs/top0), `BARO_NO_COAL=1`, `BARO_COAL_WV=2|4|8`, `BARO_HEAD_S2=1`, `BARO_GEMV_S1=1` (force S=1 GEMV), `BARO_VERIFY_F32=1` (f32 verify path), `BARO_LOGIT_DUMP_POS=n` (top2 margin at absolute pos). All default-off; defaults = measured best.

Parity campaign (2026-12-14): suite `bench/muse-parity-suite.py` (6 prompts × plain/dflash × forced/greedy vs llama ref, receipts `.work/muse-glimmer/parity-suite-base2/`). Baseline: plain forced 1198/1203 — all 5 flips near-tie (post-softcap gaps 0.006–0.032; llama.cpp self-flips one). Refuted by experiment: split-K order (`BARO_GEMV_S1=1` identical flips), sequential attn dot (`-D BARO_ATTN_SEQ_DEF=1` identical flips), two-pass softmax (`-D BARO_ATTN_2PASS_DEF=1` identical flips, muse-coder experiment). Verify-f32 closes part of the dflash gap (224→227/231).

Forcefeed probe (`BARO_VERIFY_FORCEFEED=1`, teacher-forced verify): bf16-coal 225/252/253, f32-rows 226/254/252 vs plain 229/255/254 — internal gap is the same near-tie class (dump gaps 0.03–0.08 at extra flips; coal also flips run-to-run at identical conditioning, no atomics found — staging-race audit queued). Parity ceiling (muse verdict + evidence): all plain flips gap ≤0.032 and llama.cpp itself flips ≥1 position run-to-run, so bit-exact vs ggml threading is ill-defined at ties. Suite bar: plain forced ≥99.5% with per-flip margin proof.

GGML-order GEMV probe (`-D BARO_GEMV_GGML_DEF=1`, Q8_1 activations + integer factored dots in `kq_lane_part_ggml`): forced agreement **identical** (229/231, 255/256, 254/256) at 19 tok/s probe speed — refuted (fourth component). Remaining lane: warp/tree reduce pairing + rms/rope/softmax sum orders vs ggml (bit-match every kernel = multi-kernel lane), plus coal determinism audit. Muse-coder pane closed 2026-12-14 by user takeover; coordinator finished the experiment (receipts `parity-suite-base2/*-ggmlforced.log`).

Handicap sweep (2026-12-14, user-directed root-cause pass): (1) omp `smol` role was muse itself → title-gen + speculative compaction hit the single np1 slot concurrently (76 stream-closed events, failed compactions in pane log). Fixed: `smol: google/gemini-2.5-flash-lite`. (2) agent-xl 262144 YaRN default reverted: default agent preset is native 131072 (xl/max opt-in ablations; YaRN quality unproven at working length, compaction fires too late at 262K). (3) Dead `llama-8090`/`llama-8091` providers removed from models.yml. (4) DFlash2 draft enabled on the agent preset: loads at 131072 q8 KV (23.0GB used), slot `speculative:true`, decode probe 103 tok/s (short prompt; bench-prompt figure 67.0 at 16K f16 vs 40.5 plain). xl/max presets stay draft-off (VRAM). Serve left UP: `MUSE_PROFILE=agent` (131072 native, draft, np1, q8).

Top-5 bug sweep (2026-12-14, user-directed): (1) `serve_muse.sh` TIMEOUT default was 1800 → gpu-wait daemon **killed the serve tree at 30 min** (source-confirmed); default now `TIMEOUT=0` = omit `--timeout` (bounded bench serves pass an explicit value). (2) Stale-binary guards in launcher + gate listed 4 of ~16 imported sources → silent stale serves; both lists now cover the full import closure with existence checks. (3) Gate now requires a live serve with `n_ctx == MUSE_TMAX` for agent profiles (was passing against a 16K serve while panes overflowed). (4) Draft GGUF required only when `MUSE_DFLASH=1`. (5) omp `compaction.idleThresholdTokens` 200000 > muse window → set 100000 (home config). Receipts: client cmdline has no `--timeout`; gate PASS agent / FAIL xl-mismatch; gate FAIL on touched `kernels/sample.mojo`, PASS after rebuild.

## 9. Agent mode: muse as coder (self-improving loop)

Muse is not only the model under test; it is a working coder agent on this repo.

- **Serve stays loaded** for agent work: default `serve` profile = mojo-baro (baro-serve + engine-kv8-64k, TMAX 65536 pack) on 8095; llama `agent*` profiles remain fallback for >64K needs. (Superseded 2026-12-14: earlier text prescribed `MUSE_TMAX=65536` llama serve; omp sends ~36.7K schema tokens/request so <64K ctx overflows regardless of engine.) Benches: single-script stop→bench→restart only; never leave the serve down (pane retry deaths). Coordination via brainnet only (herdr retired).
- **omp harness**: provider `llama-8095` in `~/.omp/agent/models.yml` (model `muse-glimmer-30b-esper4`, selector `llama-8095/muse-glimmer-30b-esper4`). herdr pane: `herdr agent start muse-coder --kind omp -- --model llama-8095/muse-glimmer-30b-esper4 --approval-mode yolo`. All 6 canonical MCPs connect (codebase-memory, cois-hub, amarbaro-devtools, toolscript, code-atlas, agentmodder) = 100% tools parity with qwen agent stack. Agent profile mirror: `profiles/agent/muse.toml`.
- **System prompt**: `~/Brain/mojo/mojo-baro/muse-system-prompt.md` (locations, tools order, work loop, GPU/kernel rules). SkillOpt gate: `muse_sleep_loop.py` cases scored 6/6 with both the short base prompt and this full agent prompt (2026-12-14) — no handicap detected; override via `MUSE_SYSTEM_PROMPT=<file>`. Official sampling defaults untouched (gates set temp=0 per request).
- **Mojo consolidation sleeps**: `bench/qwen-harness-loop/muse_sleep_loop.mojo` (clone of qwen `sleep_loop.mojo`, dual-shape health for baro/llama serves, shared `muse_lessons.md`, cases `cases_muse_sleep.jsonl`). Live-verified 6/6 on muse serve. Python twin `muse_sleep_loop.py` remains the fast scorer. Wrong -> lesson -> inject -> retry in-round, both implementations.
- **Dispatch loop**: coordinator writes brief (file) -> `herd brief` to muse-coder pane -> muse reads system prompt + this protocol, implements experiments in-tree, benches via gpu-wait (champion serve stopped first, coordinator restarts after), writes report file + DONE push. Coordinator verifies receipts, commits, restarts serve (restart-on-win, section 6). Mistakes loop back as sleep lessons.
- **Brainnet both sides**: coordinator `brain-ask` before theory/memory calls; muse instructed likewise in its system prompt.

## 10. Champion loop standard (2026-12-14, user-directed: recreate the qwen4 loop for muse)
**Finetuned kernel from start (enforced 2026-12-14):** generic kernels are baseline only. Muse bring-up included wavewait-guided finetuning of its hot kernels (tiled prefill attention landed padded-v2: kv8 forced 230/231, 8K prefill 60.2s -> 51.7s); every new model repeats this pass before "done" (protocol `~/Brain/protocols/model-bring-up`, gpu-kernels rule 26, gate stage in `bench/model-bringup-gate.sh`). Mistakes become numbered rules + SINDEX entries same turn.

Everything qwen4's loop has, muse has as standard. No ad-hoc launches.

**Single sources of truth** (one owner per concern; edit there, nowhere else):

| concern | source of truth |
|---|---|
| serve profiles/env | `bench/qwen-harness-loop/muse_champion.env` (+ `serve_muse.sh` mechanics) |
| protocol/rules | this file |
| consolidated lessons | `bench/qwen-harness-loop/muse_lessons.md` |
| muse system prompt | `~/Brain/mojo/mojo-baro/muse-system-prompt.md` (SkillOpt-scored) |
| champion numbers | `docs/BASELINE.md` / README muse row; bench receipts `.work/muse-glimmer/parity-suite-base2/` |
| agent tool profile | `profiles/agent/muse.toml` (mirrors qwen dev: toolscript + codebase-memory) |

**Fast sleep (always):** before muse work, `muse_sleep_loop.py` (fast scorer) + mojo twin must pass settings gate (`enforce_muse_gate.sh`, incl. live-serve `n_ctx` check for agent profiles). Wrong answer → lesson (failure class + executable fix) → inject → retry in-round. Never hand-fix a repeated mistake without a lesson entry same turn.

**Deep sleep (every session that changes kernels/prompts, and on demand):** `MUSE_CASES=cases_muse_deep.jsonl` — cases mined from `~/Brain/SINDEX/mojo-baro.md` + qwen4 `lessons.md` (deduped). This is the cross-model transfer mechanism: weights do not transfer, lessons + prompt do. Run: `MUSE_CASES=bench/qwen-harness-loop/cases_muse_deep.jsonl MUSE_ROUNDS=3 python3 bench/qwen-harness-loop/muse_sleep_loop.py --run` against the 8095 serve; new lessons land in `muse_lessons.md`, prompt changes only via scored SkillOpt rounds (apply winner only, handicap check vs base prompt).

**Codebase-memory standard:** graph-first (`search_graph`/`trace_path`/`get_code_snippet`/`query_graph`) before grep/read for structure, both coordinator and muse. Grep only for literals/edit lines. Unindexed/stale → `cbm-index -m fast` same turn.

**Brainnet enforced:** `brain-ask` before any theory/memory/rule answer, both sides, every deciding turn. Muse system prompt mandates it; coordinator does it (this sweep: coal/gemv/prefill/kv/megakernel keyword queries).

**Serve standard (2026-12-14 pivot):** champion default = **mojo-baro native** (`serve` profile: baro-serve front-end + `engine-kv8-64k`, pack-64k TMAX=65536, plain decode, no gpu-wait timeout — bounded timeouts are for benches only). Llama profiles (`llama-serve` target 67.0 tok/s, `agent*` 131K+) are reference/fallback. Baro Responses adapter fixed 2026-12-14 (role-less reasoning/function_call items converted, not copied — receipt: omp-shaped replay 200 on `/responses` + `/v1/responses`). Known gaps on the push path: mojo prefill at 32K context is slow (>300s first turn, llama ~30s warm-cache), prefix-cache default-on for muse engine not yet wired, native draft acceptance still broken-gated. Bench windows that stop the serve must be single-script stop→bench→restart and short (pane retry deaths observed 2026-12-14). `smol` role off-slot (`google/gemini-2.5-flash-lite`). Cache bar: steady-state prefix reuse ~100% (measured 2026-12-14 on agent serve: 32K stable prefix, `cache_n=32009/32011` = 99.99%, 0.1s warm vs 30.6s cold; read via `/completion` timings `cache_n` — `/slots` reports 0 after completion). Restart-on-win: any verified better setting restarts the serve same turn.

**Work queue (one lane at a time, coordinator verifies receipts):** item 2 coal staging → opencode lane (brief `.work/muse-glimmer/opencode-coal-brief.md`); item 5 pair fusions → muse-coder loop; item 4 int8 KV (sites: `mg_kv_write`, `mg_kv_write_batch`, `mg_attn_decode`, `mg_attn_batch` in `kernels/mg_ops.mojo` + KV buffer allocation in `serve/muse_glimmer.mojo`; design: per-(pos,kvh) amax scales, gated `BARO_KVQ8_DEF`, teacher-forced gate); item 1 verify-f32 = **refuted as default** (10–13 vs 25–34 tok/s, acceptance unchanged, chat fidelity 225 vs 231 — receipts `parity-suite-base2/*item1*`); item 2 coal stage2 (opencode lane) = implemented gated `BARO_COAL_STAGE2_DEF`, **refuted on speed** (true stage2 clean-worktree build: draft 26.7 vs 27.2 tok/s, verify_s 8.42 vs 8.26; forced 227/231 within the ±1–2 tok coal-nondeterminism band), kept default-off; item 3 R_PF sweep = **refuted** (8 aborts ROCr, 32 arena OOB at `serve/muse_glimmer.mojo:501`; R_PF is coupled to NB=16 + arena offsets, 16 standard; prefill tuning goes through wavewait, not arena edits). Receipts: `parity-suite-base2/*item1*`, `*coalverify*`, `*item3*` logs; lessons `muse-item{1,2,3}-*`.

**Dispatch discipline:** coordination is **brainnet-only** (herdr retired 2026-12-14): `brain-net state` first, `claim` before work, `emit` sense/pain/reward at milestones, `release` with receipt. Briefs are files; panes get one-line pointers via their brainnet topic. Muse/opencode implement + bench in-tree, coordinator verifies, commits, restarts-on-win. Not everything at once: one item per lane, GPU serialized via gpu-wait.
**Wait budget (never wait longer than the job):** before any bench/capture, stop our own serve first (`bench/qwen-harness-loop/stop_muse_serve.sh`, full gpu-wait job id, verifies GPU free in 20s) — never queue behind ourselves (2026-12-14: truncated-id cancel left the serve exclusive for 4 min while a capture waited). Every wait deadline = job timeout + 60s max; bash timeouts match the inner job timeout, never 2-3x it. Captures/benches that cannot get GPU within 60s fail loud and restart the serve, they do not sit in queue. Serve-down windows stay short: stop, run (capture ~15-60s), restart serve, gate, smoke, same turn.
