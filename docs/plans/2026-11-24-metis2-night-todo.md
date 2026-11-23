# Metis 2 night (2026-11-24, 6 h, Mario asleep): todo, ticked as work lands

Goal: trainer near 70% MFU (now 46.5%), a better tok4 (codex Astra lane), then Metis 2 = 2x params on tok4, trained
before morning. Data: permissive + open-model synthetic only (no closed-model text). Clocks: LACT A/B allowed
(Brain OS note before/after, restore AI-2500-uv125). Tools: wavewait (GPU), corewait (host), heaptide (memory).
Kaggle ($10 credits): CPU/NVIDIA side jobs (data prep, tokenizing); our trainer kernels are gfx1100-only.

## Rules (Mario, 2026-11-23/24, binding all night)
1. Never idle. Mario sleeps; decide alone, or build both options and test which is better.
2. Goal: an evolved Metis by morning, smarter AND faster; the target is perfection.
3. Trainer MFU target about 70% (now 46.5%): optimize every lever (shape, clocks, fusions, attention).
4. Measure with our tools: wavewait (GPU), corewait (host), heaptide (memory).
5. tok4 by codex gpt-6.2-astra + an agy partner: goal = mojo-baro and baro.apk maximum parity, CoT, dreams, neurons,
   speed and quality. Codex, agy and I talk and advise each other in room `metis2`.
6. Verify lane claims also with opencode / omp on OpenRouter.
7. After near-70% MFU and a better tok4: train Metis 2 on tok4 with 2x params, on the tokens we have plus the best data
   found. No oversize model: a big model without enough tokens is a small model that runs slower.
8. Metis 2 skills: master coder, CoT, works with people and understands their needs, asks questions when unsure.
9. Data: permissive + open-model synthetic only (no closed-model text).
10. Budget: 6 h, until Mario wakes. If Metis 2 loses to the current Metis: report and keep both.
11. Use every resource, creatively: this box, Kaggle (data prep + eval, $10 credits), the Flip4 at will (apk parity),
    the free tiers in the compute index.
12. LACT clock A/B allowed: Brain OS note before and after, restore AI-2500-uv125 at the end.
13. Housekeeping between steps; monitors over gpu-wait; no stuck jobs.
14. Use toolscript (run_js) for read batches and chains.
15. Ask questions up front, then work without waiting.
16. Training runs in chunks of 10 minutes, checked between chunks (loss, bpb, NaN, step time, VRAM).
17. Sleep rounds and neuron surgeries may run between training chunks.
18. Invent new training methods; train Metis 2 like my own model. Candidates (each one A/B'd on a 10-minute chunk):
    G-stack warm start (L10 = Metis 1's 5 layers each duplicated, function-near-preserving, tokens saved), embedding
    transplant to tok4 (new ids = mean of old pieces), sequence curriculum (S512 -> S2048 -> S4096), ask-dreams
    (ambiguous asks where the graded right move is a clarifying question), code-execution dreams (Mojo/py snippets
    graded by running them), sleep + surgery between chunks.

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
- [ ] T8 Train Metis 2 in 10-minute chunks (metis-train.sh CHUNK), checked between; sleep rounds / neuron surgery between
      chunks; SkillOpt on its prompts (dream writer, chat template); gates at the end; morning report
