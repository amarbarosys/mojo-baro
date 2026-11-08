## VERDICT
PASS · 17 tracked C/C++ files compiled with `-Wall -Wextra` before and after; 4 real defects reproduced and fixed (3 reproduced before the fix, 1 by code path only); one measured memory win; ASan+UBSan run on ternary-ref.c and helpers_check.c.
commits: 8 (branch `lane-cmemopt`, b1ca7fd..HEAD) · deleted LOC: 32 lines in `git diff --numstat` (about 15 of them dead code, the rest replaced) + a 17,272 B tracked binary · bugs fixed: 4 · memory wins: 1
- `bench/latentos-ipc-probe.c` hash_device: hot path D2H of 2 GiB + SHA-256 · before 3.64 s / 2,267,416 KB peak RSS · after 2.32 s / 236,752 KB (repeat 3.15 s / 2,267,976 KB vs 2.27 s / 236,908 KB) · input: the probe, 2 GiB IPC buffer, sha256 match PASS in all four runs
stale candidates (listed, not deleted):
- `bench/latentos-ipc-probe.c`: only `bench/q4x-prompts-16k/a-capabilities.txt:718` and `docs/CAPABILITIES.md:760` (receipt text)
- `bench/t3b-ipc-free-probe.c`: only `docs/releases/v0.5.7.md:30` and a docstring in `serve/latent_ipc.mojo:280`
- `shim/tools/hipblaslt-tune.cpp`: only `shim/tools/README.md` (no build target)
- exported symbols with zero callers, left alone because they are Mojo-facing API: `amarbaro_workspace_bytes` (header only), `st_pos`, `st_reset` (tools/soft-think/soft_shim.c), `los_equal`, `los_wipe` (latentos/crypto_shim.c)
open risks:
- the pre-fix tune OOB (`res[-1]`) was not reproduced; sizes 0 and 1 never reach it. Fix rests on the code path.
- `bench/ggml-harness/op_bench.c` and `bench/ggml-mmvq/mmvq_shapes.c` cannot link here: `~/llama.cpp-master/build/bin/libggml-hip.so` does not exist (pre-existing red; compile-only checked).
- `op_bench.c:98` still calls deprecated `ggml_flash_attn_ext_set_prec`. llama.cpp-master wants `ggml_prec_set_acc`, the imports checkout has no such function. Not changed: cannot run the binary.
- the final tree was not re-run through `latentos/tests/standalone.sh` (the only file it uses, crypto_shim.c, is untouched; baseline stands).
- the shim dead-code commit (ca9523c) was compile-checked, not re-run on the GPU; the workspace fix itself (739c28b) was run.

skills read: memory-optimization, cpp-performance-optimization (named in the boss's mid-lane message; read before any edit), lanes, ops, batched-refactor-sweeps; Read-first line of lane-memopt-common.md re-read. Tools cpp-layout, perf-hot, alloc-sites, bench-ab were not used: no struct layout, CPU hot spot or allocation site was in play (the one measured path used `/usr/bin/time`).

## Baseline (before any edit, `systemd-run --scope MemoryMax=8G`)
Compile-only (`-c`), `.work/cmemopt/warn.sh`. Include roots: `~/llama.cpp`, `~/llama.cpp-master`, `~/Projects/imports/llama.cpp`, `/opt/rocm`.

| file | warnings | note |
|---|---|---|
| bench/ggml-harness/op_bench.c | 1 | deprecated `ggml_flash_attn_ext_set_prec` |
| bench/latentos-ipc-probe.c, bench/t3b-ipc-free-probe.c | 0 | first run had 2 errors: script lacked `-I/opt/rocm/include -D__HIP_PLATFORM_AMD__`; fixed the script |
| shim/src/amarbaro_shim.cpp | 2 | both in `/opt/rocm/.../hipblaslt-ext.hpp` |
| shim/tools/hipblaslt-tune.cpp | 16 | 14 `-Wunused-result` on hipError_t + the same 2 header ones |
| cpu/android/mojo_rt_shim.c (NDK clang) | 2 | unused parameters in two stubs, intentional |
| the other 11 files | 0 | |

Other baselines:
- `latentos/tests/standalone.sh`: all 7 PASS lines, rc 0 (`.work/cmemopt/standalone.base.log`).
- `tools/b3s-check.py --selftest`: with system python it fails on `No module named 'gguf'` (pre-existing); with `.venv/bin/python` PASS.
- helpers_check plain and ASan/UBSan: PASS. ternary-ref.so built with ASan+UBSan (`-fno-sanitize-recover=undefined`) driven by the selftest: PASS, no report.
- clang `--analyze` over all 17 files: only tools/spirv-probe/host.c, malloc leaks on failure paths of a one-shot harness (cold, left).
- not run: `tools/spirv-probe/run.sh` (needs the lab host over ssh), `cpu/android/probe.sh` (no adb device; the shim compiled with the NDK clang), `tools/soft-think/build.sh` (needs the Mojo build; soft_shim.c compiled), mtmd-embed-build.sh (same flags compiled by hand).

## Final
Same script on the final tree: every file at or below its baseline. hipblaslt-tune.cpp 16 -> 2 (header only); everything else unchanged. `git status` clean.

## Commits
1. `869e142` chore(bench): untrack the committed `bench/ggml-mmvq/mmvq_shapes` ELF (17,272 B), add it to .gitignore like op_bench. No script reads the tracked bytes; its rpath pointed at a build dir that has no HIP lib.
2. `739c28b` fix(shim): the NN and NT GEMM entries share one workspace that was shrunk to the last tune only. New gate `shim/tools/shim-ws-check.c`. Input: NN 16x512x16384 f16 (splitK 16, 524288 B), then NT 1024^3, then NN again. Before: `Memory access fault by GPU node-1 on address 0x58000`, core dump, rc 134. After: PASS, rc 0, rerun diff 0. Pre-fix stdout was lost in the crash, so only the fault line is recorded.
3. `ca9523c` refactor(shim): removed write-only `have_algo`, `have_algo_nt`, `algo_ws`, `device_id`, two empty namespaces, a duplicate `amarbaro_sync` declaration, `<memory>`. grep pasted in the commit. `amarbaro_ctx` is opaque to Mojo. No byte claim (not measured).
4. `7cb4e32` perf(bench): latentos-ipc-probe hashes in 64 MiB chunks via EVP; numbers in the VERDICT block. Its "copy under 10ms" bar fails before and after (20-24 ms), so the exit code stays 1 (pre-existing).
5. `ded9396` fix(shim): hipblaslt-tune: `bA` could stay -1 and then `res[bA]` was read; heuristic status and 14 HIP calls unchecked. 16 -> 2 warnings. OOB not reproduced (see open risks).
6. `b347286` fix(a2): llama-force read from an empty document vector. Input: prompts dir with `sets`=16, `L16/doclen`=16, no `L32768/p01-water.tokens`. Before: segfault rc 139. After: `FAIL llama-force: document has 0 tokens ...` rc 1. CPU only, GPU hidden with `HIP_VISIBLE_DEVICES=-1`.
7. `a60ea31` (subject `fix(vision): mtmd-embed exited 0 after a failed or truncated .bemb write`): input OUT.bemb=/dev/full. Before: rc 0 and the JSON line. After: rc 1, `FAIL write /dev/full`.
8. `3e060e1` refactor(ternary-ref): dropped a dangling banner (2 LOC). Selftest PASS before and after.

## GPU use
One queued job, `gpu-wait run --timeout 300 --vram 5 --label cmemopt-b1b2-ipc`, script `.work/cmemopt/gpujob.sh`: ws-check (before/after), hipblaslt-tune sizes 0/1/512, ipc probe twice per arm. Receipts in `.work/cmemopt/gpu/`. Queue was empty and VRAM free when launched; the whiteboard was not reachable from this worktree, so its GPU holds were not read. The llama-force and mtmd-embed repros ran CPU-only with the GPU hidden.

## Findings not acted on
- `op_bench.c` `fill()` allocates and quantizes once per arm (up to 256 arms); `mmvq_shapes.c` quantizes once and copies. Candidate for a startup-time win, GPU-only, unmeasured.
- `soft_shim.c` `st_open` leaks on its error paths and never unmaps; one process, cold.
- `mtmd-oracle.cpp` `on_eval` allocates the readback buffer before the contiguity check; cold.
