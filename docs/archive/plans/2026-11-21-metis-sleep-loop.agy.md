# Critique: Metis Sleep Loop and Sleep Prereg (2026-11-21)

Verdict: The sleep loop plan adapts arXiv 2606.03979 aggressively to a 72.6M dense model, but suffers from five critical failure modes: generator mode collapse, a noisy 16-row dev gate, dense capacity interference, lack of tool formatting in rehearsal, and target runtime divergence.

Critique prepared by `agy-partner` following [partner-workflow.md](file:///home/mario/Brain/protocols/lanes/partner-workflow.md).
DeepSeek second opinion receipt: [chat_url](https://chat.deepseek.com/a/chat/s/ce5bfee6-015a-4149-8b79-eb9f70de6d70) (tab `AAA29F43E1E9463DF712680F4F8EE34D`).

---

## 1. Top 5 Risks

### Risk 1: The Closed-Loop Self-Distillation Trap (Zero Novelty on Weak Families)
- **Location:** [2026-11-21-metis-sleep-prereg.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-prereg.md#L19-L22) and [metis-wake.sh](file:///home/mario/Projects/mojo/mojo-baro/miniagi/latent/metis-wake.sh).
- **Failure mechanism:** In REM dreaming, Metis generates synthetic tasks, but answers are sampled from the **frozen start model** at temperature 0.7 and filtered by the execution checker.
- **Why this breaks:** The start model already failed on the fragile families during the active phase. Sampling from that same model cannot discover correct execution policies for skills it does not possess. The checker filter keeps only lucky syntax flukes or degenerate shortcuts. Prior experiments in this repo already proved that self-distillation yielded no signal:
  > "Prior here: plain self-distill gave no signal twice (P5a +2.30 pp; fly-connectome teacher/EMA/dreams all TIE)."
- **Impact:** REM dreaming will train the model on hallucinations that pass syntax checks, reinforcing degenerate behavior on weak tool families.

### Risk 2: The 16-Row Dev Gate is a Pure Noise Detector
- **Location:** [2026-11-21-metis-sleep-prereg.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-prereg.md#L26-L28) and [metis-sleep-round.sh:63-66](file:///home/mario/Projects/mojo/mojo-baro/miniagi/latent/metis-sleep-round.sh#L63-L66).
- **Failure mechanism:** A2 gates each of 3 dream rounds on whether toolgate rises on a 16-row dev split (`$dv -gt $pdev`), rolling back if not.
- **Why this breaks:** On a discrete 16-row binary split, a single row change represents 6.25 percentage points. Over 3 rounds, random binomial noise dominates:
  1. Spurious acceptance: A damaging update that coincidentally flips 1 row passes the gate.
  2. Spurious rollback: A genuinely helpful representation that fails 1 edge case gets discarded.
  3. Gate overfitting: Gating three successive 200-step rounds on the exact same 16 rows selects weights specifically memorizing those 16 prompts (Goodhart's Law).
- **Impact:** High false-rollback rate and leaked dev-split variance.

### Risk 3: Catastrophic Tool Interference in a 72.6M Dense Model
- **Location:** [2026-11-21-metis-sleep-loop.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-loop.md#L27-L32) and [2026-11-21-metis-sleep-prereg.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-prereg.md#L3-L7).
- **Failure mechanism:** arXiv 2606.03979 relies on modular capacity expansion (Hope / Continuum Memory System): new low-rank experts absorb new memories while base modules remain stable. In contrast, Metis adapts this by fine-tuning all 72.6M dense parameters directly (or folding LoRA into base weights via synaptic pruning).
- **Why this breaks:** At 72.6M parameters, representational capacity is tightly packed. Updating all weights on targeted failure turns directly shifts decision boundaries for previously stable tools. The stability-plasticity trade-off cannot be bypassed by dense folding.
- **Impact:** Improving fragile tool families degrades accuracy on unmonitored tool families.

### Risk 4: Pretraining Rehearsal Protects Text BPB, Not Tool Call Syntax
- **Location:** [2026-11-21-metis-sleep-prereg.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-prereg.md#L14-L16).
- **Failure mechanism:** Rehearsal consists of 70% pretraining mix tokens to prevent perplexity rise (`test_bpb rise <= 0.5%`).
- **Why this breaks:** General text pretraining tokens provide zero supervisory signal for tool calling grammar (`<|im_start|>assistant`, JSON tool signatures, argument schemas). While pretraining data keeps `test_bpb` low, the remaining 30% fine-tuning volume on synthetic dreams exerts unregularized pressure on tool grammar.
- **Impact:** The model preserves language fluency while tool-call formatting drifts into hallucinations or runaway repetition loops (row-42 runaway risk).

### Risk 5: Disconnect Between Oracle Evaluation and Mobile Quantized Deployment
- **Location:** [2026-11-21-metis-sleep-loop.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-loop.md#L32-L37) and [2026-11-21-metis-sleep-prereg.md](file:///home/mario/Projects/mojo/mojo-baro/docs/plans/2026-11-21-metis-sleep-prereg.md#L40-L41).
- **Failure mechanism:** Toolgate 56 runs on host llama.cpp (CUDA/HIP) in FP32/Q8_0, while phone deployment runs via mobile engine runtime (baro.apk on Xiaomi + Flip4).
- **Why this breaks:** As admitted in the prereg notes, Spark serve toolgate is currently 0/56 due to front-render bugs. If the nightly cycle gate evaluates exclusively on the host oracle, quantization errors and mobile runtime parsing quirks will slip into production builds on devices.
- **Impact:** Silent degradation on edge devices despite green host gate passes.

---

## 2. The Single Cheapest Falsifier

**Test: Dream Template Degeneracy & Non-Rehearsed Family Transfer (Zero GPU training, <2 minutes CPU).**

Before spending GPU minutes on A2 dream rounds:
1. **Entropy / Template Collapse Check (0 GPU sec):**
   Run `metis-wake.sh dream` on the start checkpoint to generate 100 dream tasks into `.work/sleep/test_dreams.jsonl`.
   Measure distinct 3-gram ratio and unique tool argument diversity:
   ```bash
   jq -r '.prompt' .work/sleep/test_dreams.jsonl | tr '[:upper:]' '[:lower:]' | sort | uniq -c | sort -nr
   ```
   **Falsification condition:** If >70% of generated dream tasks match fewer than 4 recurring templates (e.g. repeated `calc` expressions or constant `now` questions), REM dreaming is falsified immediately as trivial template collapse.
2. **Oracle Cross-Family Transfer Check (1 CPU pass, 30 sec):**
   Evaluate A1 (NREM consolidate) vs frozen start model on a completely held-out tool family with held-out phrasings. If A1 achieves no transfer gain over start, dreaming on start-model-sampled answers cannot succeed.

---

## 3. What to Change

| Component | Current Design | Proposed Amendment | Effort |
|---|---|---|---|
| **Dev Split Gate** | 16 rows, strict binary step rise (`$dv > $pdev`) | Expand dev split to at least 48 rows, or gate on a smoothed composite score: `tool_accuracy - 2.0 * bpb_delta`. Rollback only on statistically significant drop. | **XS (<25 LOC)** in `metis-sleep-round.sh` |
| **Rehearsal Mix** | 70% raw pretraining text | Split rehearsal: 50% pretraining text + 20% golden verified tool execution trajectories across all supported tools. Prevents tool grammar drift. | **S (<40 LOC)** in `metis-wake.sh` |
| **Dream Teacher** | Frozen 72.6M start model (T=0.7) | For weak families where start model accuracy is <30%, do not self-sample answers. Use teacher distillation (e.g. host oracle or browser DeepSeek via `amarbaro-devtools`) or strict rejection sampling with schema validation. | **M (<80 LOC)** in `metis-wake.sh` |
| **Edge Validation Gate** | Host llama.cpp toolgate 56 | Nightly cycle gate must run the 8-case verification on the actual quantized Q8_0 artifact under the target runtime before phone push. | **S (<30 LOC)** in `metis-sleep-loop.md` |
| **Rollback Safeguard** | Local folder rollback only | Version-tagged checkpoint symlink (`metis-active.gguf` -> `metis-YYYYMMDD.gguf`) with automatic phone rollback if battery/thermal threshold is breached during daytime active phase. | **S (<30 LOC)** in `sleep-cut.sh` |

---

## 4. Summary Recommendation

Do not proceed to multi-round A2 dreaming until the dream generator's lexical entropy is verified and the dev gate is broadened beyond 16 rows. Run A1 (consolidate wake) and the template collapse falsifier first.
