# Metis 2 night (2026-11-24, 6 h, Mario asleep): todo, ticked as work lands

Goal: trainer near 70% MFU (now 46.5%), a better tok4 (codex Astra lane), then Metis 2 = 2x params on tok4, trained
before morning. Data: permissive + open-model synthetic only (no closed-model text). Clocks: LACT A/B allowed
(Brain OS note before/after, restore AI-2500-uv125). Tools: wavewait (GPU), corewait (host), heaptide (memory).
Kaggle ($10 credits): CPU/NVIDIA side jobs (data prep, tokenizing); our trainer kernels are gfx1100-only.

## Resources (mapped 2026-11-24)
| resource | use tonight |
|---|---|
| 7900 XTX (gfx1100, 24 GB) | step-time probes, MFU kernels, Metis 2 training (gpu-wait, cap 2) |
| 7800X3D 16 threads, 61 GB RAM | tokenizer arms (codex/agy), corpus encode, data filters |
| Disk: 66 GB free on /home | downloads capped: subsets only, no full Stack v2 |
| Kaggle (amarbaro, CLI ok, 2x T4, ~30 h/week, $10) | data prep + llama.cpp eval of checkpoints (NVIDIA: no trainer) |
| Flip4 R5CTB2LHPDE | baro.apk parity: ids + decode speed vs spark for tok4 + Metis 2 |
| codex gpt-6.2-astra (w116), agy Gemini 3.8 Flash (w117) | tok4 lanes, room `metis2` |
| omp / opencode (OpenRouter free) | independent verification of lane claims |
| wavewait / corewait / heaptide | GPU stalls by class, host loop, memory growth (VRAM) |
| Lightning AI, Colab, SageMaker Lab (free tiers) | spare: only if Kaggle is short |

## Todo
- [ ] T1 tok4 lane: codex gpt-6.2-astra in herdr, brief `docs/lanes/2026-11-24-tok4-astra-brief.md`, report file
- [ ] T2 Shape: 2x params config (~145M), step-time + memory probe (heaptide --gpu), 2 starts
- [ ] T3 Profile: wavewait --by-class on one step of the 2x shape; corewait on the host loop
- [ ] T4 Clock A/B: LACT profiles, ms/step + W, OS note before/after
- [ ] T5 Fusions ranked by T3 (rms into GEMM A-load, swiglu epilogue, adamw+refresh, attention LDS), each dW-gated
- [ ] T6 Data: license + size check (crawl4ai) and download: code (The Stack v2 permissive / OpenCoder), CoT (NuminaMath,
      OpenMathInstruct-2), dialogue (OASST2), clarifying questions (AmbigQA/ClarQ); Kaggle for prep if useful
- [ ] T7 Adopt tok4 (lane report + own check), build corpus, prereg Metis 2 (bars frozen)
- [ ] T8 Train Metis 2 chunked + resumable (metis-train.sh), gates at the end; morning report
