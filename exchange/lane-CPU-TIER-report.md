# Lane cpu-tier report (2026-11-10)

**VERDICT: READY on this host, 6.2 tok/s. The CPU engine decodes the dense 9B with no GPU in the process, and its
forced ids equal the GPU engine's on 1280 of 1280 positions (20 prompts x 64).** The tree is clean at `7472c01` on
`lane-cpu-tier`. The second physical host is UNVERIFIED (QUESTION sent to wSJ:p4, plan decision 3).

Parity claim, stated as the boss asked: **CPU byte parity holds against a GPU build with `-D BARO_SHARED_EXP=1` on
the launch path. `kernels/mega.mojo` imports std `rsqrt`/`cos`/`sin`, so the megakernel is NOT in the parity claim.**
The step 5 gate therefore uses a GPU reference built with `-D BARO_SHARED_EXP=1` and run with `BARO_MEGA=0`. The gate
reads both back before it compares. The flag comes from the binary's own ISA: the SSM conv kernel has 0 `v_rsq_f32`.
The engine has no echo for this flag. BARO_MEGA, BARO_PREFILL, BARO_REPLAY_M, BARO_SERVE, the pack and tmax come from
the engine log.

## Gates

| gate | command | exit | result | evidence |
|---|---|---|---|---|
| layer parity (steps 1b, 2) | `bash bench/check-cpu-layer.sh` | 0 | 28 stages 0 mismatches x 8 steps; mutant fails rope + delta only; default-flag digest == main | `.work/cpu-tier-gate.txt`, `exchange/receipts/cpu-parity/5/layer-gate-*.txt` |
| engine step 3 | `QUICK=3 NTOK=1 bash bench/check-cpu-engine.sh` | 0 | first token 3/3, control 3/3, mutant 0/3 | `exchange/receipts/cpu-parity/3/` |
| engine step 4 | `QUICK=3 NTOK=8 bash bench/check-cpu-engine.sh` | 0 | 24/24, control 24/24, mutant 1/24 | `exchange/receipts/cpu-parity/4/` |
| engine step 5 | `bash bench/check-cpu-engine.sh` (20 x 64) | 0 | CPU 1280/1280 (20 of 20 at 100%), control 1280/1280, mutant 62/1280 | `exchange/receipts/cpu-parity/5/` |
| user path step 6 | `bwrap --bind / / --dev /dev --proc /proc -- .work/s6/run.sh` | 0 | baro-front + engine_cpu, no `/dev/kfd` or `/dev/dri`, 0 GPU libraries mapped, one chat: "Jupiter, Saturn, and Uranus", finish stop | `exchange/receipts/cpu-parity/6/` |

Test count. Before: 1 layer gate of 14 stages, 0 engine gates, 0 run-tests entries for the CPU tier. After: 28 stages,
1 engine gate with 3 tiers, and 2 run-tests entries (`test_cpu_layer`, the `engine_cpu` build). The boss runs
`run-tests.sh` and ci-checks on the merged tree; I did not run them here, per the lane rules. I checked the new ci
greps by hand: the tree is clean, and a planted `from max.gpu` line and a planted `from bexp import exp` line are
both caught.

## Steps

| step | commit | test | mismatches |
|---|---|---|---|
| 1b SSM step, FFN ops, argmax | `cc52b85` (kernel import), `059d849` | check-cpu-layer.sh | 0 on 27 stages (conv: 8932, then 3209, then 0) |
| 2 pack | `059d849` | `pack` stage vs `load_pack` device bytes | 0 bytes of 2.6 GB, 5/5 tensors |
| 3 engine, one thread | `309458a` | check-cpu-engine QUICK=3 NTOK=1 | 0/3; heaptide: n=2 and n=6 both 1935 allocations |
| 4 thread pool | `f30d7ee` | check-cpu-engine QUICK=3 NTOK=8 | 0/24; ids equal at 1, 4, 6, 8, 12 and 16 threads |
| 5 engine gate | `afb8490` | check-cpu-engine 20 x 64 | 0/1280 (first run 1/1280, see below) |
| ci + run-tests lines | `7472c01` | greps checked by hand | n/a |
| 6 user path | no code (receipts only) | sandboxed chat over curl | n/a |

## What went wrong, in order of cost

1. **The first step 5 run failed at 1279/1280.** The CPU logits differed from the GPU's from the first token on:
   21.0333 against 21.0307. Every op had passed the harness, so the defect was in what the engine linked, not in an
   op. A per-layer dump diff (`BARO_DUMP`, a 1-token prompt, every position) put the first divergence at token 0,
   layer 7, FFN half. On that same residual row the layer-7 FFN ops were bitwise in the harness. Cause:
   `cpu/ops.mojo` took `exp` and `log` from `bexp`, and their meaning follows `-D BARO_SHARED_EXP`. The harness is
   built with the flag and `engine_cpu` was not, so the engine ran std exp and log. Fix: the CPU tier imports
   `fexp32` and `flog32` directly. A ci grep now refuses the flag-dependent names. After the fix the two engines'
   dumps are equal in every element of 30 tokens x 32 layers x 2 halves. The step 3 and step 4 gates passed with the
   std-exp engine: their ids matched, but their logits were not bitwise.
2. **Conv took two repairs.** Repair 1 was the std `rsqrt` in `kernels/ssm.mojo` (boss-approved import change). It
   left 3209 mismatches, all from step 3 on, the first step with 4 nonzero taps. Repair 2 was the tap order read
   from the kernel ISA: `t = w1*cw1` comes first, then `fma(w0, cw0, t)`. Reading the ISA first (kernel-parity
   rule 2) would have saved one GPU run.
3. **Harness bugs, each cost one run.** A download helper copied a 1024-float device plane into a 32-float list and
   corrupted the heap. The harness import needed `-I .`. The GPU engine without `BARO_SERVE=1` ran its demo; the
   gate's read-back caught that before any number was read.

Rules for `docs/rules.md`. That file is out of this lane's scope, so these are for the boss to land:
- A CPU op that calls a flag-dependent helper follows the build flag silently. The CPU tier calls the fixed
  helpers (`fexp32`, `flog32`, `frsq32`, `fsincos32`). Now gated in `tools/ci-checks.sh`.
- A device-to-host helper copies a sub-buffer of exactly the host length, never the whole device buffer.
- Before spelling a multi-term float sum on the CPU, read the kernel ISA for the grouping. Zero-valued terms
  hide a wrong grouping until the state fills.
- Bitwise ops in a harness do not prove a bitwise engine. Only the engine's own gate and a dump diff do.

## Frozen predictions against the result

| prediction | result |
|---|---|
| 1b: GEMV/rms 0 | HOLDS |
| 1b: conv 0 once rsqrt is shared | MISS: a second cause, the tap grouping |
| 1b: gated > 0 unpatched | MISS: 0, hidden by the bf16 cast |
| 1b: eg mismatch from log1p | MISS: 0 on 256 inputs |
| 1b: delta 0, argmax 3/3 | HOLDS |
| 2: pack 5/5 bytes equal | HOLDS |
| 4: ids equal at every thread count | HOLDS |
| 4: 4 to 8 tok/s at 16 threads | MISS: 3.71 (spinning workers on SMT siblings); 8 threads 7.27 tok/s, 5.6x one thread |
| 4: RssAnon under +100 MB | HOLDS (61.7 to 61.8 MB) |
| 5 (plan): 100% on 20/20, confidence 60% | MISS on run 1 (19/20, build-flag defect), HOLDS on the fixed tree |
| 5: 6 to 7.5 tok/s alone at 8 threads | HOLDS: 6.18 at box load 15; roof 12.3 (55 GB/s / 4.47 GB per token) |
| 5 (plan): RSS above page cache < 1 GB | HOLDS: RssAnon 68.5 MB; VmRSS 4.45 GB is the mapped pack |

The plan wanted the speed prediction before the engine first ran. The one-thread smoke run (0.9 s/token) came
first; this is stated in `bench/cpu-parity-protocol.md`.

## LOC (git numstat vs main, against the plan table)

| file | plan | actual | why over |
|---|---|---|---|
| `cpu/ops.mojo` | +60 | +43 net (+88 -45) | under: the pointer form replaced the List form |
| `cpu/pack.mojo` | 50 | 57 | bounds check per tensor, tier-tensor refusal |
| `cpu/pool.mojo` | 40 | 87 | persistent workers instead of a pthread start per GEMV (about 250 GEMVs per token; the start cost was estimated, not measured); the atomic shared block |
| `cpu/engine_cpu.mojo` | 220 | 386 | not in the estimate: the force field, MARGIN and DUMP debug lines in the GPU engine's formats (they found the step 5 defect), the stack token writer for zero allocations, the RSS line, the 14-name weight table |
| `kernels/test_cpu_layer.mojo` | +80 | +228 net | SSM layer (16 buffers, 11 stages), argmax, pack, f32 rmsnorm, the TEST_FFN_X probe |
| `bench/check-cpu-engine.sh` | 50 | 69 | read-backs (serve, pack, mega, prefill, replay, ISA flag), control and mutant arms |
| `tools/ci-checks.sh` + `run-tests.sh` | 10 | 8 | |
| `kernels/ssm.mojo` (not in the plan) | 0 | +2 -2 | boss-approved import; **no wavewait capture: ISA identical by isa-diff, receipt `exchange/receipts/cpu-parity/1b-ssm-import-isa-identical.txt`** (288 of 288 GPU code objects byte-identical, default build, main vs lane) |
| **total code** | **about 510** | **about 880** | the engine and the test take 300 of the 370 |

No q8 row dot. The q4 pack has no q8 tensor, so nothing could test one (QUESTION sent, no override came). The greedy
pick reuses `serve/sample_ref.mojo`; no new argmax was written. Reuse search: `serve/harness.mojo` `load_pack` (the
pack test's reference), `serve/serve_proto.mojo` and `serve/wire.mojo` (request loop), `cpu/android/probe_pthread.mojo`
(the pthread shape). `bench/cpu-gemv.mojo` gave the host roof.

## What no run exercised

- A second physical host. Step 6 hid the GPU from the process on this machine (`bwrap --dev /dev`). Driver modules
  stayed loaded.
- Throughput under load. Step 6 decoded at 0.48 tok/s while another session's python held about 9 cores (load 38).
  The static spin pool degrades badly when cores are taken.
- Sampling at T > 0: `sample_row_ref` is wired, but no gate compares it to the GPU sampler.
- A cancel during decode (only idle cancels are handled), stop sequences beyond the chat's EOS, and prompts over 123
  positions. The attention head was bitwise to position 5000 in the harness on layer 3 only.
- MoE, K-quant packs, the megakernel path, batched prefill (prefill replays the decode step: 8.6 s for 59 tokens).

## Skills read (how far)

mojo-baro hub (whole), mojo-dev hub (whole; route table), mojo-lean (whole), mojo-syntax (whole),
memory-optimization (whole, plus `references/mojo.md` and `references/parallelism.md` in full), bench-gates hub
(whole; route table), gpu-kernels hub (whole), kernel-parity (whole, rules 1 to 12), inference-kernels (whole), corewait
(whole), gate-authoring (whole), reverse-arm-gates (whole), lanes hub (whole), ops hub (whole),
mojo-nightly-lane-builder (compile-error table, reviewer bug classes, worktree, measuring, gate discipline, 1.1 and 1.3
sections; the Changelog skipped), article-craft (whole, before this report).

run-tests: exchange/receipts/cpu-tier/run-tests.log, rc=0 (boss run on c6f7818)
