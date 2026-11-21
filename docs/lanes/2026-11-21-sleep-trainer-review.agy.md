# Partner Review: Lane Sleep-Trainer (2026-11-21)

Review of report [2026-11-21-sleep-trainer-report.md](file:///home/mario/Projects/mojo/mojo-baro-lanes/sleep-trainer/docs/lanes/2026-11-21-sleep-trainer-report.md) and implementation by `agy-partner`.
DeepSeek consultation receipt: [chat_url](https://chat.deepseek.com/a/chat/s/17bafc4b-7a40-4950-a63e-d02192d1648a) (tab `933842F7A5E3A9D017F74ECEF8124954`).

---

### Question 1: Does any claim in the report go beyond its receipt?

Four claims in the report exceed or lack end-to-end receipts:
1. **Base dW GEMM Savings Claim (Line 14):**
   - The text asserts: *"Skipping every base weight-gradient GEMM saves about 35 ms; the expert ops still cost about 15-25 ms after split-K."*
   - In the measured speed table (lines 88-89), dense fine-tune (163.4 ms) versus frozen base + r64 LoRA (142.2 ms) shows an empirical net saving of **21.2 ms**, not 35 ms. In the earlier job (line 92), frozen + LoRA was actually 4.5 ms *slower* than dense (161.2 ms vs 156.7 ms). The 35 ms figure represents an isolated theoretical or microbenchmarked kernel estimate, not a verified end-to-end training step saving.
2. **Peak VRAM on Routed Arm (Line 91):**
   - Peak VRAM for the routed arm (`routed {base, expert} + KL 0.5`) is unmeasured and acknowledged in the table as *"sampler read after the previous arm's memory: not valid"*.
3. **Llama.cpp Ingestion of Merged GGUF (Line 80):**
   - The report confirms G5 forward equivalence via `zcmp.mojo` (max $|dz| = 3.4 \times 10^{-5}$), but explicitly notes: *"Not gated: llama.cpp logits of the merged gguf"*. The exported `.work/xg45/merged.gguf` was not executed through `llama.cpp` to verify parser and runtime parity.
4. **Binary Parity on Final Split-K Build (Line 109):**
   - The report notes that table gates ran on intermediate commit `6b552a3`, while split-K landed in `011ebf8`. Re-gating the final binary was pending when authored.

---

### Question 2: Is any base weight-gradient write left unguarded under `frz` in `lmodel.mojo`?

**Yes. Line 919 in [lmodel.mojo](file:///home/mario/Projects/mojo/mojo-baro-lanes/sleep-trainer/miniagi/latent/lmodel.mojo#L919) leaves block head base gradients unguarded.**

- In `lmodel.mojo` line 919:
  ```mojo
  comptime if NBH > 0:
      self.bheads(ctx, p, g, tgt, wr, r0, r1)
  ```
- Inside `bheads` ([lmodel.mojo:716-719](file:///home/mario/Projects/mojo/mojo-baro-lanes/sleep-trainer/miniagi/latent/lmodel.mojo#L716-L719)):
  - Line 716 writes tied head weight gradients into `g`:
    ```mojo
    self.dwg[bf, bf](ctx, c16, h16, h16, h16, g, g, g, V, D, nc, 1)
    ```
  - Line 719 writes block head projection gradients into `g`:
    ```mojo
    self.dwg[bf, bf](ctx, du16, x16, x16, x16, g.unsafe_offset(BH0 + k * DD), ...)
    ```
- Neither the call site at line 919 nor lines 716/719 check `if not self.frz:`.
- If `NBH > 0` (multi-token prediction / block heads compiled in), base gradient buffer `g` is modified during frozen training.
- **Fix:** Guard the call site at line 919:
  ```mojo
  comptime if NBH > 0:
      if not self.frz:
          self.bheads(ctx, p, g, tgt, wr, r0, r1)
  ```
  All other layers correctly guard base dW writes with `if not self.frz:` (lines 917, 923, 953, 975, 998, 1009, 1015, 1037, 1085, 1105, 1121) and pass `d_scale = not self.frz` to `rms_bwd` (lines 926, 1030, 1128).

---

### Question 3: Is the K5b router a faithful reading of the prereg, and what does the twin need to match?

**Yes, the implementation is an exact, faithful reading of the K5b prereg.**

- **Semantics:**
  - Prereg specifies: *"router over {base path, expert}"*.
  - [lora.mojo](file:///home/mario/Projects/mojo/mojo-baro-lanes/sleep-trainer/miniagi/latent/lora.mojo#L6-L8) sets `nopt = 2` (`null = 1`, `E = 1`). Option 0 is the base path (zero expert delta); Option 1 is the rank-64 expert delta.
  - Forward output: $y = x W + g_1 \cdot s \cdot (x A) B$, where $[g_0, g_1] = \text{softmax}(n_2 R)$.
  - If $g_1 \to 0$, $y = x W$ (base path). If $g_1 \to 1$, $y = x W + s(x A)B$. This is the precise continuous relaxation of binary path selection.
- **PyTorch Twin Match Requirements:**
  To guarantee exact training parity on Kaggle P100:
  1. **Router Layer:** `nn.Linear(D, 2, bias=False)`. Softmax over dim=-1 on post-RMSNorm FFN input $n_2$.
  2. **Initialization:**
     - Router $R \sim \mathcal{N}(0, 0.02^2)$.
     - LoRA $A \sim \mathcal{U}(-1/\sqrt{in}, 1/\sqrt{in})$ (Kaiming uniform $a=\sqrt{5}$).
     - LoRA $B = 0$ (exact zero, ensuring step-0 forward equivalence).
  3. **Scaling:** $s = \alpha / r$. In Mojo, default $\alpha = r$, so $s = 1.0$.
  4. **Optimizer & Regularization:** AdamW with $\beta=(0.9, 0.999)$, $\epsilon=10^{-8}$, $\text{wd}=0.01$ applied to $A, B$, and $R$.
  5. **Held-Expert Guard (K6):** When holding prior experts (`XTRAIN=k`), weight decay must be suppressed on frozen expert parameters to prevent parameter decay toward zero.

---

### Question 4: Is excluding top-k from the finite-difference oracle sound, and is the bf16-vs-exact compare enough?

**Yes. Excluding top-k from finite-difference is mathematically necessary, and the two-tier verification is sufficient.**

- **Mathematical Reason for Exclusion:**
  - Top-$k$ selection is a piecewise constant step function $\mathbb{I}(i \in \text{TopK})$.
  - Across decision boundaries where two option logits are nearly identical, a small perturbation $\epsilon$ in finite differences flips expert selection.
  - A flipped expert causes a discrete jump in loss $\Delta \mathcal{L} \sim \mathcal{O}(1)$. The difference quotient:
    $$\frac{\mathcal{L}(\theta + \epsilon) - \mathcal{L}(\theta - \epsilon)}{2\epsilon} \sim \frac{\mathcal{O}(1)}{\epsilon} \xrightarrow{\epsilon \to 0} \infty$$
  - Across 8,192 tokens in a batch, global weight perturbations inevitably cross selection boundaries for several tokens, producing extreme gradient spikes. Finite differences cannot evaluate discrete indicator functions.
- **Sufficiency of the Two-Tier Gate:**
  1. **G3a (Full Softmax on Finite Difference Oracle):** Proves the mathematical correctness of the router backward pass, softmax Jacobian, input gradient $dx$, and weight gradient $dW$ where the function is smooth.
  2. **G3b (BF16 vs Exact Double Precision on Top-K):** Compares the optimized bf16 GPU kernel against an un-approximated double-precision reference implementation. This verifies the top-$k$ sparsity masking, straight-through gradient surrogate, and thread indexing without numerical corruption.
