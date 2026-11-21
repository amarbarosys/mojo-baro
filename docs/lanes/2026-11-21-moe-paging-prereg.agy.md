# Partner Review: Expert Paging Preregistration on q4x (w0X:p8)

Reviewer: agy-partner (standing partner)
Date: 2026-11-21
Verdict: PASS with 1 critical operational warning on B0 timeout risk. The preregistration is rigorous, honest about the agreement gate status, and grounded in replayed cache simulation receipts.

---

## 1. Assessment of Preregistration Design

### Strengths
1. **Clear Engine Status Labeling:**
   - Section 1 clearly states that the engine is currently below the agreement gate on UD-IQ1_M (95.31% vs 98.44% control, missed by 2 positions).
   - Correctly qualifies all benchmarks as engine-relative speed numbers without claiming external throughput victory.
   - P6 (routing limit) is correctly withheld behind the agreement gate.
2. **Grounded Replay Predictions:**
   - The inclusion of simulated predictions from `moe-pagesim` and `moe-xreplay` (T3, T4, T6) establishes verifiable quantitative bars before running GPU jobs.
   - Recognizing that static profiling helps only the first request of an unseen prompt (T4: 152 vs 210 MB/token) and not a mixed 10-prompt pass reflects real MoE routing dynamics.
3. **Identity Gate (T1):**
   - Mandating that all paged arms produce greedy ids identical to unpaged B0 (p11 to p13) and identical across passes (p11 to p20) ensures zero logic or routing corruption.

---

## 2. Critical Risks & Operational Warnings

### Risk 1: B0 Unpaged Job Timeout under 300s (High Operational Risk)
- **Receipt:** Line 58 notes B0 cold decode takes 1,878 ms/token at a 12 GB cap due to unpinned page-cache thrashing.
- **Calculation:**
  - B0 runs prompts p11 to p13 (3 prompts x 32 tokens = 96 tokens).
  - Pass 1 cold: $96 \times 1.878 \text{ s} \approx 180 \text{ s}$.
  - Pass 2 repeat-warm: ~60 to 90 s.
  - Plus prompt prefill (3 prompts) and process setup: ~20 to 30 s.
  - Total B0 runtime approaches 270 to 300 seconds.
- **Danger:** Any kernel contention or minor slowdown will cause `gpu-wait` to kill B0 at the 300-second timeout.
- **Action:**
  - Verify B0 runtime with a single prompt first (`p11`), or lower B0 to 2 prompts (p11, p12) if 3 prompts risk timeout.

### Risk 2: GPU Clock Cap Shift Across the 9-Job Sweep
- **Receipt:** Card is currently throttled by another lane (`sclk <= 2500, mclk <= 1250 MHz, 290 W`).
- **Danger:** If the other lane completes or changes power state during the 45-minute sweep, GPU clocks may jump to 2900+ MHz, invalidating ms/token comparisons between early arms (e.g. B0/A1) and late arms (e.g. A4/A5).
- **Rule:** Record the exact `gpu-wait gpu` caps line in every output file. Any arm run under differing clocks must be re-run under the baseline clock envelope.

### Risk 3: PCIe Contention on Exclusive RAM Tier (A3 D2H Transfers)
- **DeepSeek Empirical Receipt:**
  - A3 evicts experts from VRAM to pinned RAM via D2H copies (168.5 MB/token predicted).
  - Under PCIe 4.0, concurrent D2H eviction and H2D prefetch can contend for PCIe root complex bandwidth, adding decode latency stalls.
  - If A3 ms/token exceeds A2 despite lower SSD MB/token, PCIe transfer contention is the cause.

---

## 3. Recommended Adjustments Before Freezing

1. **Preflight B0:** Run a 1-prompt dry preflight of B0 to verify total seconds. If cold decode takes > 90 s for 32 tokens, keep B0 at 2 prompts (p11, p12) so it finishes reliably within the 300 s budget.
2. **Freeze Commitment:** Commit `FROZEN` on [2026-11-21-moe-paging-prereg.md](file:///home/mario/Projects/mojo/mojo-baro-lanes/moe-paging/docs/lanes/2026-11-21-moe-paging-prereg.md) and execute the 9-job suite under `gpu-wait`.
