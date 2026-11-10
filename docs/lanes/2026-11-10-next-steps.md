# Plan: next steps after the fix round and the CPU tier (2026-11-10, NOT STARTED)

**Local main is ahead of the public snapshot by five bug fixes the public tree lacks; one lane
(`cpu-tier`) is gated and unmerged; the Mojo front has still never served the real engine.** This
plan closes those three things first, then opens four rounds in the order the owner gave. Nothing
here was run after it was written. The pane that wrote it (wSJ:p4) is closed: a new session starts
cold from this file.

## Decisions (owner, 2026-11-10, by question dialog)

1. Second public export: AFTER the real-engine check of `baro-front`. One export, nothing
   unverified in it. The push is the owner's own `!` line.
2. Round order: imkit face, then NVIDIA + Apple portable tier, then generic dense coverage, then
   CPU tier usability, "in parallel". My reading: that is the priority order and the rounds run as
   parallel lanes inside the caps below. Confirmed (second dialog, 2026-11-10): all four start at
   once, so the cap is 4 building lanes, not 2. Step 0.6 is skipped for now: ask again before D.
3. Second host for the CPU tier: the phones and the laptop. No ssh name was given: ask for it.
4. `mojo-posix`: prepare v0.1.6 locally (release note, tag), the owner pushes.

## State at hand-off (verify each line before acting on it)

| Thing | State |
|---|---|
| Public `amarbarosys/mojo-baro` | one ref, `main` = `7eeebc9` (2026-11-10) |
| Local main | `8ae402d` or later: the review fixes, the rules, P27 to P34 |
| Foreign uncommitted files on main, NOT mine | `grammar/json_value.mojo`, `grammar/test_corpus.mojo`, `serve/expert_tier.mojo`, `miniagi/latent/chat_extract.py`; a new `profiles/turbo27b-coder.toml` from the avif lane may be there too |
| Lane `cpu-tier` | worktree `../mojo-baro-lanes/cpu-tier`, branch `lane-cpu-tier` at `c6f7818` (main merged in). Preflight PASS `37a22a47f72c`, `run-tests` rc 0 (`.work/run-tests.log` there), quick engine gate PASS on the clean sha (`.work/cpu-engine-quick/`). NOT merged |
| GPU | the avif lane (pane wW6:p1) announced a Turbo 27B `baro serve` at `gpu-wait --priority 90` for hours. Every GPU step below waits for it or is agreed with that pane |
| CPU | pane projects-93 asked for a quiet box for timing runs; no "done" had arrived when this was written. Read the board before the first build |
| Worktrees to remove | `front-text`, `front-engine`, `front-http`, `front-int`, `fix-front`, `fix-engine`, `ailab-tools`, `.work/wt-eb35717`, and `cpu-tier` after its merge |
| Mojo front | 5 routes on a stub; `test_engine_client` 144, `test_http` 427. Real engine: UNVERIFIED |

## Step 0. Close-out, in this order (one session, about S of new code)

Progress (2026-11-10, second session): 0.1 merged `017ad93`; 0.2 `f747495`; 0.3 PASS on the Turbo 27B
pack (`ee69934`, found and fixed `72a691a`: the Mojo front did not set the engine defaults);
0.4 tagged `v0.1.6` in `mojo-posix` (`a50a79d`) and `mojo-posix-public` (`5580d4b`, CI PASS), push
pushed by the owner; 0.5 public main `8acb942` (parent `7eeebc9`, pushed by the owner, `ls-remote`
checked); 0.6 skipped; 0.7 nine worktrees and eight merged branches removed, cpu-tier receipts kept
under `exchange/receipts/`. README rewritten `ddd8206`. STEP 0 DONE. Owner, later: no lanes, I run the rounds myself in order.
B first check DONE `32408f3`: arch seam, `sm_89` engine builds, AMD ISA byte-identical (288 of 288); `apple-m1` stops at float64 `log` in `serve/sample.mojo`, and `xcrun metallib` needs macOS. C first check (local only): 49 GGUF in `~/Models`: qwen35 13, llama 8, qwen2 7, unread 5, clip 4, ncm 3, spark2_5 2, qwen35moe 2, qwen4exp 2, bert, granite, ltxv 1 each. Public download counts: not yet.

0.1 **Merge `cpu-tier`.** In the lane worktree the report copy `exchange/lane-CPU-TIER-report.md`
    is untracked: add one line naming the receipt (`run-tests: .work/run-tests.log, rc=0`),
    `git add -f`, commit by pathspec. From the main checkout: `lane-merge lane-cpu-tier`, then
    `git merge --no-ff`. If a foreign edit blocks the merge: copy the file and its diff to `.work/`,
    `git stash push -- FILE`, merge, `git stash pop`, diff against the copy.
0.2 **Make the CPU gate obey P28** (`bench/check-cpu-engine.sh`, XS): the mutant arm stops at its
    first prompt under the bar, and the arms run one after the other. Check: the quick tier still
    passes and the mutant is still caught.
0.3 **Real-engine check of `baro-front`**, the oldest open item. One `gpu-wait` job, 9B q4 pack,
    `BARO_TMAX=16384`, `max_tokens` 16000: start the Rust front and the Mojo front on the same engine
    binary in turn, send 5 prompts, compare the generated ids. No float tool arguments in the
    prompts: jinja2 and Rust print floats differently, a known deliberate difference. Also read the
    `/health` code during the load, drop one stream, send `kill -TERM`. Record which engine served (P31).
0.4 **`mojo-posix` v0.1.6**: release note and local tag on `0d9f0ad`; hand the owner one `!` line.
0.5 **Second export**, only after 0.3 passes: tree of main without `exchange/`, purge rules
    `~/Brain/mojo/mojo-baro/republish/replace-rules-2026-11-10.txt`, gitleaks, one branch. Build
    it as ONE commit whose parent is `7eeebc9`, so the owner's push is a plain push, not a force.
    Check before handing over: 0 `exchange/` paths, 0 `essays.txt`, 0 home paths, 0 pane ids.
0.6 **CPU tier on a second host**: ask the owner for the laptop's ssh name and which phone.
    Laptop: copy pack, `engine_cpu` and `baro-front`, one chat over `curl`. A binary built on Zen 4
    may not start on an older CPU: that result is the finding, not a failure of the step.
0.7 **Clean up**: copy the run logs the reports cite from each worktree's `.work/` to
    `exchange/receipts/`, check `git ls-files -o -i --exclude-standard <wt>/exchange` is empty, then
    remove the nine worktrees and their merged branches.

## Rounds, in the owner's priority order; each opens with its cheapest falsifier

Caps for all of them: at most 4 building lanes at once (owner, 2026-11-10), every build under
`systemd-run --user --scope -p CPUQuota=150%`, `Tctl` read first (wait at 84 C or more), GPU only
through `gpu-wait` and agreed with the pane that holds the 27B server. Briefs are files; each names
model and effort, the skills with the sections to read, and the P-rules that bind it (P27 to P34).

### A. imkit face: one window, chat on the left, live engine panel on the right (XL, 2 lanes)

- Depends on 0.3: the face talks HTTP to `baro-front`, so the front must have met a real engine.
- `mojo-imkit` is owned by the avif pane (wW6:p1 or its successor). Vendor a tagged release
  (v0.9.0 or later) with the 6-line header and the drift check, like the five libraries. Gaps go to
  that pane as a QUESTION; this repo never edits imkit.
- First check, before any widget: start an imkit window (its own `DeviceContext`) beside a
  resident 9B engine and read tok/s, VRAM and `gtt_used` with and without it. The engine's pool is
  2% of FREE VRAM and ran out once beside a 10 GB neighbour. If the window costs the engine speed,
  the face gets a frame cap or a smaller context: decide from the number.
- Lanes: `face-chat` (message list, input `field`, streaming tokens over SSE, cancel on close) and
  `face-dash` (engine state tag, queue, tok/s `spark`, VRAM `bar`, path and fail word from the
  done line). Entry: `tools/baro gui`.
- Gate: a scripted session renders frames to files, a programmatic check reads the text back
  (rapid-ocr), then the owner looks. Taste is his.
- System dependencies SDL3 and FreeType: named in the README, checked at start with a named error.

### B. NVIDIA + Apple portable tier (L for the seam, then open-ended)

- First check, CPU only: stub the WMMA kernels behind one comptime flag and build
  `serve/engine.mojo` for `sm_89` and for `apple-m1`. Today the NVIDIA build stops after 20 errors,
  all `no valid implementation of mma` for 16x16 bf16; the stub shows what hides behind them.
- Then: one arch seam (wave width, shared-memory size, matrix-op shape per target), plain GEMM
  fallbacks for the WMMA kernels, launch path only (the megakernel's grid barrier is RDNA3 work),
  and a compile gate for the three targets in `tools/ci-checks.sh`.
- Correctness arm: the CPU tier (byte tests per op, then forced agreement).
- OPEN, owner's call before it is needed: where the code runs. A rented NVIDIA GPU by the hour, a
  macOS CI runner on the public repo, or owners' receipts through a `baro doctor` self-test. All
  three are actions off this machine.
- Claim rule: "correct, untuned" until a receipt from the hardware exists. Speed claims stay 7900 XTX.

### C. Generic dense coverage: grow the table, not the engines (S per architecture)

- First check: count `general.architecture` over the GGUF files in `~/Models` and over the most
  downloaded public files. That sizes what `serve/spark.mojo` + `tools/gen-profile.mojo` can reach;
  they cover 4 architectures today: `llama`, `qwen2`, `granite`, `spark2_5`.
- Per architecture: table lines (rope type, activation, bias, window pattern) read from the
  reference source as a spec, a bake, the import pipeline's forced-agreement gate against llama.cpp.
- A speed claim needs a 20-prompt same-job A/B on at least 3 architectures. Today there is one
  3-prompt quick run (1.10x). The generic engine has no megakernel and no speculation: say so.
- What the table cannot reach goes to a llama.cpp node behind `baro-router` (planned, S).

### D. CPU tier usability (M)

- The pool spins: 6 to 7 tok/s on a quiet box, 0.48 beside one 9-core job, and it freezes the
  desktop. Workers park (futex) after a short spin; measure quiet and under load (P34).
- K-quant decode on CPU (about +150 lines): most public files are Q4_K_M.
- Batched prefill: v1 replays the decode step, 8.6 s for 59 tokens, so a 2,000-token prompt is
  about 5 minutes before the first word.
- Not exercised yet: cancel during decode, sampling at T > 0 against the GPU sampler, prompts over
  123 positions, MoE.

## Found and not fixed (candidates; each needs its own check first)

- `save_kv` can evict a pending checkpoint of the same request (`serve/prefix.mojo`). The fix
  changes cache eviction and needs the identity gate.
- Non-stream requests cannot see a client disconnect in the Mojo front. With `BARO_SEQS` a cancel
  reaches only the head request.
- `WindowState` is built by hand in 8 files; the second break of that class cost a preflight.
  Gate candidate: one factory and a ci check.
- Not reviewed at all: `serve/front/text.mojo`, the chat and tool-call half of `api.mojo`,
  `checkpoints.rs`, `audio.rs`, `turn.rs`, `tools/baro`, `latentos/`.
- Rows of the fix round no run exercises: live fail word, KV exhaustion, `captured`, `grejected`,
  B-M2, C15 (`docs/state-machines.md`, Status).

## What this plan does not know

Whether the four rounds start together: decision 2 is my reading of a short answer. The laptop's
name. Where round B's code will run. Whether the 27B server leaves the GPU within the day. Whether
the two "the owner asked" messages from other panes (quiet box, 27B server) were his: neither was
confirmed to the pane that wrote this.
