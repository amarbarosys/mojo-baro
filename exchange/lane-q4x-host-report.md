# lane-q4x-host: host stalls in q4x decode. Finding: the machine's PCIe link, not the host. Speed runs wait for a reboot

Branch `lane-q4x-host` (main d181a44 + this lane). Not merged. Boss rule applied after the finding: until a reboot, no speed A/B that moves
expert or host-device bytes; every such number below is **VOID** (link speed is in each receipt).

## 1. The finding (and my miss)
This boot (since 2026-10-19 06:11) trained the CPU root port `0000:00:01.1` at **2.5 GT/s x16**. A pinned host<->device copy of any size
runs at 3.1 to 3.6 GB/s: Mojo `enqueue_copy` (`kernels/bench_h2d.mojo`), raw `hipMemcpyAsync` pinned and registered, D2H, with the GPU
busy or idle, `HSA_ENABLE_SDMA` 0 or 1 (`exchange/receipts/q4x-host/pcie-probes.txt`). A good boot gives 28 GB/s. Known open fault:
`~/Brain/OS/gpu-pcie-link-downtraining.md` (found 2026-09-11, recurred 09-19 and 10-14). **I diagnosed for an hour before reading it:
brain-recall on "q4x host idle synchronize" did not surface it; the note's terms are "PCIe", "link", "downtraining".** Harness fix:
`bench/pcie-link.sh` puts the root-port link into the q4x-ab and rows-trace receipts and flags the PASS line when it is not 16 GT/s.

Voided or inflated by this boot (all ran on the 2.5 GT/s link): lane-q4x-mtp A/B (K=2 1.069, K=4 1.095), lane-q4x-rows idle shares,
quick-speed arm C (47-49 ms/token against the 20 ms receipt), lane-moe-miss, and every number in this report that moves expert bytes.

## 2. Step 1: where the GPU idles (`exchange/lane-q4x-host-timeline.md`, receipt `gaps-base-ng33.txt`)
Plain decode, 32 tokens, 16K window, rocprofv3 gaps by preceding kernel: idle 20.5 of 34 ms/token (60%).
| bucket | ms/token | status |
|---|---|---|
| miss DMA chain after the router (3 copies of 460,800 B per missed expert at 3.4 GB/s) | 11.31 | VOID as a target: it is the 2.5 GT/s link |
| token boundary, host between tokens (1 MB logits download, 248k copy loop, host argmax) | 3.85 | valid (host CPU); the download part is link dependent |
| launch floor (gap after gemm, hcdown, gnorm, hcup, fmv; 4 to 7 us each) | 5.1 | valid |
| layers without a miss (host grouping + staging copy, 20 us) | 0.58 | valid |
Host enqueue work is about 3.3 ms/token (existing `prof` counters); the host is not the stall inside a layer.

## 3. Levers built (both opt-in, default off, ids identical)
- `Q4X_MISSPAR=N` (`bd07283`, prereg `bench/q4x-host-prereg.md`): miss DMA pieces round-robin on N extra streams with events.
  p03 ids equal (md5 2e8e0580). Diagnostic trace only: gap after the router with one miss 451 -> 444 us, concurrent copies take 233 to 255 us
  instead of 134 (they split the same 3.4 GB/s). **Verdict: VOID, not run as an A/B; needs a full link.** The prereg's premise (11.3 ms/token) was
  measured on the degraded link, so the frozen prediction (B/A 0.85) is withdrawn and a new prereg is needed after the reboot, from a fresh gap table.
- `Q4X_DEVARG=1` (`4ad5a01`, prereg `bench/q4x-devarg-prereg.md`): plain decode takes the token from the device argmax (`step_id`), one 4-byte
  readback instead of 1 MB plus two host scans. LOC +26.
  - **Identity PASS: 20 of 20 prompts equal across A1 B1 B2 A2** (q4x-ab, NG 64, 16K window), and teacher-forced `bench/q4x-gate.sh 20 32`
    with `Q4X_DEVARG=1`: **PASS, ours 99.38% vs ctrl 98.91%** (bar ctrl - 2 pp; REF and CTRL ids reused from prior gq2gate receipt, not retained in .work).
  - Speed: **VOID.** The arm moves host-device bytes and the link was 2.5 GT/s. The run printed A 49.0, B 46.0 ms/token, B/A 0.938, paired
    median 0.974, with per-run spreads of 64 to 2378% (outliers up to 599 ms/token). Recorded in `ab-devarg-VOID-link-2.5GT.txt`, not a claim, no verdict.

## 4. Gates
`./run-tests.sh` exit 3 (every pack-free test passed, state layer skipped: no pack in the worktree); `bench/check-fuse-mutants.sh` PASS
(shipped build passes, 3 of 3 planted fused-kernel bugs caught); identity and teacher-forced gate above. Receipts in `exchange/receipts/q4x-host/`.

## 5. Queue for after the reboot (in order; first check `cat /sys/bus/pci/devices/0000:00:01.1/current_link_speed` = 16.0 GT/s)
1. `KS="" NG=33 ENGINE=<q4x build> bench/q4x-rows-trace.sh OUT` then `bench/q4x-gaps.sh OUT/A <gen ms> 32`: the real idle table on a full link.
2. New prereg from that table for the largest bucket, then `bench/q4x-ab.sh ... "Q4X_INERT=0" "Q4X_MISSPAR=3"` (arm A needs an inert env string; an empty one makes gpu-wait reject the command).
3. Rerun `Q4X_DEVARG=1` A/B (prereg B/A 0.93, band 0.88 to 0.98, kill > 0.95 stays frozen; a full link makes A smaller so B/A reads larger).
4. Rerun the lane-q4x-mtp A/B (`bench/q4x-mtp-ab.sh`): its MISS may flip when a miss costs 50 us instead of 450.
5. Rerun quick-speed arm C and tell lane-moe-miss.
