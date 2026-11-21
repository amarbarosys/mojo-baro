# Lane eval-flake report (2026-11-21): the q4096k1 eval-only NaN and page fault

Brief: `.work/2026-11-21-eval-flake.md`. Status: **INTERIM** (cause reproduced, trainer cleared, room rule proposed;
dose arms and the N >= 200 gate still open, see "Open").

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
| p1 NaN poison | 0 to 1 | 1 | 0, bit-equal, 18 buffers filled | `eval-flake-receipts/p1-poison.txt` |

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

## What this means for the room

Any HIP job can be hit, not only the trainer. A result produced while 4 or more HIP processes were active is
suspect, even when it is finite. Proposed rule for `gpu-wait` (boss decision, the daemon is shared): cap the number
of concurrently running HIP compute jobs. Two active processes are measured clean (x2); five are measured bad (x5a);
the limit between is the open dose arm.

## Open

1. Dose arms (2 and 3 fillers) and the pre-K1 binary `q4096b0` under 4 fillers (kernel version split).
2. `hip-poison-gate.sh` with its mutant build (the gate must be shown to fail).
3. N >= 200 eval-only runs, 0 NaN, 0 fault, bit-equal, with the co-runner count recorded per run.
4. Driver side (needs Mario, machine state): kernel 7.3.5 + hsa-rocr 10.1; `amdgpu.cwsr_enable`, MES firmware.
