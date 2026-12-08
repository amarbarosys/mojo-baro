# Lane eval-flake report (2026-11-21): the q4096k1 eval-only NaN and page fault

Brief: `.work/2026-11-21-eval-flake.md`. Status: **DONE** for the room-level fix (cause reproduced, trainer cleared, gpu-wait capped at 2
jobs, 203 clean runs under the cap). The driver itself is not fixed, see "Open".

## Verdict

The trainer is not at fault. The NaN, the page fault and (new) **finite but wrong results** appear when several HIP
compute processes are active on the card at the same time. The kernel log marks each event as a fault in privileged
mode (`sq_intr ... priv 1`, type 2 memory violation and type 1 illegal instruction), which is the wave save/restore
trap handler that runs when the GPU scheduler preempts a wave. No eval-only code path is involved: the same forward
pass is bit-equal in 70 of 70 runs with at most one other process, and bit-equal under a NaN poison of every device
buffer.

## Evidence

| arm | co-running HIP processes | evals | bad | receipt |
|---|---|---|---|---|
| incident (prune-scan-B, 20:02:18) | 3 llama-server gates + 1 tool-parity server | 3 | 3 (2 NaN, 1 page fault) | gpu-wait jobs.db, jobs mwqrv88wgffe, mwqnxvvi1c2p, mwqny48dhzdq, mwqnzquwdc20, mwqryieolf28 |
| x1 solo loop | 0 to 1 | 30 | 0 | `eval-flake-receipts/x1-x2-clean.txt` |
| x2 two evals at once | 1 to 2 (23.8 GB VRAM peak) | 40 | 0 | same |
| x5a four llama-bench fillers | 4 active (+ 2 idle servers) | 15 | **8** (4 NaN, 1 abort with page fault, 3 finite wrong values) | `eval-flake-receipts/x5a-four-fillers.txt` |
| b0f4, pre-K1 binary `q4096b0` | 4 active | 8 | **5** (2 NaN, 3 aborts) | `eval-flake-receipts/x5-b0f4-f3.txt` |
| f3 (cancelled after 1 eval) | 3 active | 1 | 1 (finite wrong value) | same |
| p1 NaN poison | 0 to 1 | 1 | 0, bit-equal, 18 buffers filled | `eval-flake-receipts/p1-poison.txt` |
| poison gate with mutant | 0 to 1 | 3 | PASS: bit-equal, 19 buffers; mutant build gives nan | `eval-flake-receipts/poison-gate.txt` |
| gate under the cap (g1 to g6) | at most 1 other job | 133 | 0 | `eval-flake-receipts/gate-203.txt` |

- The clean value is `1.0160864747976406` (val, wseed 1, 256 windows). The three silent wrong values in x5a:
  `1.0160863468383627`, `1.0160864299797865`, `1.0160864581892282`. A NaN check alone does not catch these.
- The incident was not a 1.6% rate over 190 evals. All three failures sit inside one 71 s job (20:02:18 to 20:03:29)
  that started in the same second as three `metis-toolgate.sh` jobs (`llama-server -ngl 99`, HIP build) and ran beside
  a tool-parity server. The 187 clean evals ran with fewer co-runners.
- Not VRAM pressure: 14.6 GB peak in the incident, 14.7 GB in x5a, GTT flat at 0.5 GB. x2 ran at 23.8 GB and was clean.
- Kernel log, x5a: `sq_intr: error, type 2, priv 1` (20:36:58), `type 1, priv 1` and `type 2, priv 1` plus two
  `[gfxhub] page fault` lines (20:37:47). The incident shows the same `type 2, priv 1` lines. No such line exists in
  the journal since 2026-11-18 outside these two windows.
- Queues: the card has 8 hardware compute queues (`num_cp_queues 8`). In x5a the processes held 34 KFD queues
  (llama 5 to 6 each, the trainer 2).
- Poison: `miniagi/latent/hip_poison.c` (LD_PRELOAD) fills every `hipMalloc` with 0xFF (NaN) and adds a 2 MiB NaN red
  zone. The unchanged `q4096k1` binary gives the same bits, so the eval path reads no never-written device memory and
  nothing just past a buffer end.

- Kernel version split: the pre-K1 binary fails the same way (5 of 8), so the K1 flash kernels are not the cause.

## Fix and gate

The fix is in the room, not in the trainer: `gpu-waitd` now admits at most 2 active GPU jobs
(`~/Brain/OS/2026-11-21-gpu-wait-cap-2.md`, applied by the boss pane on Mario's decision). Gate: 203 eval-only runs
of the unchanged `q4096k1` (x1 30, x2 40, g1 to g6 133) with 0 NaN, 0 fault, every value bit-equal to
`1.0160864747976406`; no `sq_intr` or page fault line in the kernel log from 20:55 to 21:38. No kernel was edited,
so no wavewait capture applies.

Any HIP job can be hit, not only the trainer. A result produced while 4 or more HIP processes were active is
suspect, even when it is finite. Keep the run-twice, bit-equal guard of `prune-eval.sh` for result-bearing evals.

What the gate does not show: the cap counts jobs, not HIP processes. One job that starts several HIP processes
(my hazard jobs held 5) passes the cap and still corrupts itself and its one co-runner. The three-process point is
one eval (bad); the exact limit between 2 and 4 active processes is not measured, because the dose arms were
stopped (below).

## My mistake

The hazard arms were queued without `--shared` and still ran beside another lane's jobs: `ef-hazard-b0f4`
(20:44:36 to 20:49:07) beside `tool-parity-B2-js-1`, and `ef-hazard-f3` (20:54:05 to 20:54:50) beside
`tool-parity-B2-br-1`. Both arms were stopped on the boss's BLOCK; the 2-filler arm never ran. Rule in
`docs/rules.md`, ledger entry in `~/Brain/SINDEX/gpu.md`. x5a (20:35:49 to 20:40:30) ran with no other GPU job.

## Tools left behind

- `miniagi/latent/hip-corun-repro.sh`: the repro, and the gate for a driver-side fix (0 bad at 4 fillers). Run alone.
- `miniagi/latent/hip_poison.c` + `hip-poison-gate.sh`: NaN poison of every device buffer, with the `LAT_MUT=1` mutant.

## Open

1. Driver side (Mario's decision, load-time amdgpu parameters, read-only at runtime): `sched_policy=1` (HWS without
   over-subscription), `hws_max_conc_proc`, `cwsr_enable=0`. Stack: kernel 7.3.5, hsa-rocr 10.1. The check for any of
   them is `hip-corun-repro.sh` at 4 fillers, alone on the card.
2. Cap by HIP process count (`/sys/class/kfd/kfd/proc`), not by job count.
3. The limit between 2 and 4 active processes (needs the card alone: `--vram 24`, no second running job).
