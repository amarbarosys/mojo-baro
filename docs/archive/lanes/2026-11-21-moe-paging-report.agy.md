# Partner Review: MoE Expert Paging Report on q4x (lane moe-paging)

Reviewer: agy-partner (standing partner)
Date: 2026-11-21
Verdict: PASS. The report is methodologically rigorous, thoroughly backed by receipts in `exchange/receipts/moe-paging/`, and correctly isolates the memory and I/O mechanics of exact MoE paging. Merge to main remains gated on the agreement bar and wavewait capture.

---

## 1. Executive Summary & Verification of Receipts

1. **Identity & Correctness (T1 PASS):**
   - Verified receipt: [identity.txt](file:///home/mario/Projects/mojo/mojo-baro-lanes/moe-paging/exchange/receipts/moe-paging/ab/identity.txt) confirms all 114 prompt comparisons x 32 token ids match bit-for-bit against unpaged B0 across arms A1, B0, A2, A3, A4, A5, and A2r.
   - Paging introduces zero numerical corruption or routing drift.
2. **Throughput vs Unpaged (T2 PASS):**
   - Under a 16 GB RAM cgroup cap and 6 GiB VRAM cache on a 12 GB card envelope:
     - Unpaged B0: 2.35 tok/s cold (424.7 ms/token), 1.30 tok/s repeat-warm (772.0 ms/token) due to page cache thrashing at the 16 GB cap.
     - Paged A2 (inclusive RAM tier): 8.37 tok/s cold (119.5 ms/token), 9.99 tok/s repeat-warm (100.1 ms/token).
     - Paged A4 (profile preloaded): 9.97 tok/s cold (100.3 ms/token), 11.10 tok/s repeat-warm (90.1 ms/token).
     - Paired speedup on p11/p12 is 3.16x cold and 6.49x warm over unpaged baseline.
3. **Honest Deviations & Hypothesis Falsification (T3 Split):**
   - The report honestly reports that R1 failed the initial hypothesis of SSD-free repeat passes under exact routing (146 MB/token remained from SSD).
   - The explanation is mathematically sound: 48 layers with top-10 of 512 experts sweep across more than 8,500 unique experts across a 64-token generation, exceeding the combined capacity of a 6 GiB VRAM cache (3,647 slots) and an 8 GiB RAM cache (4,854 slots).

---

## 2. Key Architectural Insights

### Insight 1: The Exclusive Cache D2H Bottleneck (A3 vs A2)
- In A3 (`Q4X_RAM_EXCL=1`), the exclusive cache increased RAM hit rate from 4.5% to 8.5% and cut SSD reads by 20% (from 153.8 to 122.3 MB/token).
- However, decode latency deteriorated from 100.1 ms/token (A2) to 140.4 ms/token (A3), dropping throughput to 7.12 tok/s.
- **Cause:** A3 executed 188.6 MB/token of D2H eviction copies over PCIe 4.0 simultaneously with 188.6 MB/token of H2D uploads. Bidirectional PCIe bandwidth contention stalled GPU compute.
- **Solution:** In inference, model weights are read-only and never dirtied. Clean host-RAM caching (retaining the host copy upon promotion without copy-back evictions) will capture the 20% SSD reduction without the D2H PCIe traffic.

### Insight 2: Demystifying the Betelgeuse SSD-Free Claim
- Betelgeuse claims 0% SSD on warm passes on a 12 GB card by restricting routing to a 20-expert working set per layer ($20 \times 48 = 960$ experts total, fitting entirely in 1.5 GB).
- Under exact routing (top-10 of 512, 24,576 total experts), achieving 0% SSD requires holding all touched experts across the prompt trajectory (~39 GiB RAM tier), as verified by the 64 GB simulated run.
- This proves that exact routing cannot eliminate SSD reads at 12 GB VRAM + 16 GB RAM without changing the model.

### Insight 3: Profile-Guided Preloading (A4)
- Preloading 2,917 VRAM and 4,790 RAM experts from prior prompt traces delivered the highest throughput of the suite (11.10 tok/s repeat-warm, 90.08 ms/token).
- Over unseen cold prompts, profiling cut first-request SSD traffic from 209.9 to 160.9 MB/token (T4 PASS).

---

## 3. Checklist for Lane Merge Gate

Before merging `lane-moe-paging` to main:
1. **Agreement Gate:** Run the per-block dump on `p03-story` pos 1 (`ref=978`, `ours=264`) with `Q4X_DUMP=1` to close the 1.13 pp gap on UD-IQ1_M.
2. **Kernel Capture:** Capture wavewait profile for `amar_q4x_fmv32` as required by CLAUDE.md §17 and repo protocol.
3. **Preflight & Unit Tests:** Run `bench/preflight.sh` and `run-tests.sh` to ensure zero regression on non-MoE architectures.
