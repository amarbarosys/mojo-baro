# mojo-baro docs

One index for every file under `docs/`. Start with BASELINE for what is true today. Each line says what the doc gives and when to read it.
`.work/docs-check index --check` fails when a doc is missing here or a listed path is gone, and `.work/docs-check links` fails on a broken
relative link (build: `mojo build tools/docs-check.mojo -I . -o .work/docs-check`). A doc that is out of date stays in place when code,
protocols or settings text name it; its line here says `stale: see X`. Docs with no such reference moved to [archive](archive/README.md).

## Current truth

- [BASELINE.md](BASELINE.md): the verified numbers (champions, tok/s, bandwidth) with the command that reproduces each; read before any kernel or perf work.
- [CAPABILITIES.md](CAPABILITIES.md): every feature with its status (WORKS, PARTIAL, OFF, FAILS), date and check; read to learn whether something runs today.
- [rules.md](rules.md): one line per mistake, what broke and the rule that follows; read before scripting a gate, a queue job or a lane hand-off.
- [ENGINE-DIAGNOSTIC-AUDIT.md](ENGINE-DIAGNOSTIC-AUDIT.md): a source and receipt audit of the engine's open questions (2026-09-05, not a new benchmark); read before quoting the roof, MAX_T versus TMAX or prefill status.
- [state-machines.md](state-machines.md): the 49 implicit state machines found in the code (2026-11-09) and the worst one; read before touching pool, engine or checkpoint state.
- [ARTIFACTS.md](ARTIFACTS.md): which large untracked files on disk are live packs under old names; read before deleting anything from `.work` or the pack caches.
- [METHOD.md](METHOD.md): how a number in this repo becomes reproducible or refutable, written for a stranger with an RDNA3 card.

## How to operate

- [../README.md](../README.md): what mojo-baro is, what runs, the configuration table.
- [settings.toml](settings.toml): the source of every setting (kind, default, range, one-line summary, help); edit it, never a copy. Read by `tools/settings-check.mojo`, the face, the web settings page and the audit.
- [settings-template.toml](settings-template.toml): the profile schema of the same settings (finer groups); read by `tools/profile.mojo`.
- [operate-capabilities.toml](operate-capabilities.toml): hand-written capability, flag and best-standard rows behind the audit and the settings page.
- [claims.json](claims.json): data, not prose: eleven numbered feature claims (Teleport KV, KV pruning, MLA decode, int8 KV, ...) with what each was then, its status now and notes.
- [amd-family.md](amd-family.md): how to run the repo on another AMD card and what receipt to send back; nothing off the 7900 XTX is measured.
- [phone-adreno.md](phone-adreno.md): the phone GPU designs and tooling (Adreno 840, `phone/ph.sh`), 2026-11-20.
- [ENGINE-PACK.md](ENGINE-PACK.md): what `tools/engine-pack.mojo` writes (`pack.bin`, `index.txt`, `identity.json`) and the codec flags.

## Agent mode

- [Agent mode](agent.md) explains how to use agent tools on served models.
- [brainnet-protocol.md](brainnet-protocol.md): brain-net coordination/sync protocol (v0.2, agent-first); local spine authoritative.
- [brainnet-muse-roadmap.md](brainnet-muse-roadmap.md): brainnet + Muse fused roadmap and the champion-loop wiring standard.
- [brainnet-10-craziest.md](brainnet-10-craziest.md): ranked feasible next moves mapping sleep-paper formulas to brainnet/mojo-baro.

## Design

- [Agent lane design](design/agent-lane.md) records the server tool loop and its interfaces.

- [STATE.md](STATE.md): the state layer a user meets: checkpoints, forks, turns, sharing, with the gates that test them.
- [P1-STATE-API.md](P1-STATE-API.md): the three state routes and the LAT1 header; stale: the contract sections are unfrozen, read STATE.md first.
- [P1-FORK-TARGET.md](P1-FORK-TARGET.md): why two live nodes fit at 4k and not at 32k, with the correction of its first version.
- [BIG-MODELS.md](BIG-MODELS.md): tiered weights across VRAM, RAM and NVMe: which side computes a weight held in RAM and why.
- [batched-harness-design.md](batched-harness-design.md): why one forward for N items needs a `window.mojo` change; design only as of 2026-09-24, nothing built.
- [PLATFORM-PLAN.md](PLATFORM-PLAN.md): clients everywhere, GPU boxes as engine nodes, state moving instead of prompts; the six asks of 2026-09-17 under one rule.
- [plan-ailab-server.md](plan-ailab-server.md): the server mode for the street-sim AI lab (2026-11-06) and what already existed.

## Plans and history

- [NEXT-PLAN.md](NEXT-PLAN.md): five capability gaps and six headline capabilities; stale: a 2026-09-15 draft whose A2 steps landed 2026-09-17, see BASELINE.md.
- [A3-PLAN.md](A3-PLAN.md): the continuous-batching plan (2026-09-15) and why A2 blocks it; a codex lane worked it from 2026-09-17, see NEXT-PLAN.md and `design/multi-session-serve.md`.
- [M5-PLAN.md](M5-PLAN.md): the milestone 5 hand-off of 2026-09-01; stale: superseded 2026-09-05 by the box at its top, see BASELINE.md.
- [MOE-STAGE3-PLAN.md](MOE-STAGE3-PLAN.md): lane MOE3, the host-resident expert tier without the per-miss stall (2026-09-16); the frozen protocol is `bench/moe-tier-protocol.md`.
- [prefill-long-ctx-2026-09-11.md](prefill-long-ctx-2026-09-11.md): the long-context prefill lane result (32k in 17.0 s, 1.29x llama.cpp), not merged then; read for the method.
- [prereg-2026-11-28-reflex.md](prereg-2026-11-28-reflex.md): the frozen preregistration of the reflex round, copied from its plan before any result.
- The dated plans and preregistrations of 2026-11 are in the plans section below.

## Reference and notes

- [TOKENIZER.md](TOKENIZER.md): how text becomes ids bit-equal to llama.cpp; the Mojo tokenizer is the default path since 2026-09-08.
- [grammar.md](grammar.md): the guided-decoding library (JSON schema and regex to a pushdown automaton, token masks, rollback for speculation); the spec is `design/grammar-spec.md`.
- [features.md](features.md): features-lane user guide: request fields, knobs and the Lab panel, one section each with a curl example
- [vision.md](vision.md): image input in chat requests: the sidecar route, MoE engine only (2026-09-24).
- [moe-xpack.md](moe-xpack.md): the BAROXP01 expert-major pack format and the tools that build and verify it.
- [mtp-notes.md](mtp-notes.md): how llama.cpp implements the MTP draft head for qwen35, read before changing our MTP.
- [qwen35-ssm-notes.md](qwen35-ssm-notes.md): the exact per-token math of the qwen35 gated-delta-net block, read before touching the SSM kernels.
- [qwen4-resources.md](qwen4-resources.md): Qwen4 35B q4x BARO paths, loop adapter, serve/parity commands, agent harness resources.
- [gguf-format-notes.md](gguf-format-notes.md): a minimal GGUF v3 reader reference, checked against the Qwythos file.
- [ternary-quant-notes.md](ternary-quant-notes.md): the Q2_B3, TQ1_0 and TQ2_0 pack codecs, their kernels and the two gates; correctness only, no throughput.
- [orca27b-vram.md](orca27b-vram.md): why OrcaSAQ-27B took 25.65 GB at TMAX 1088 and how `BARO_SEQ_CAP=1` brought it to 20.93 GB.

## Generated, do not edit

- [KERNELS.md](KERNELS.md): generated, do not edit; the kernel census (file, template parameters, registry roles, users), from `tools/kernel-census.mojo`.
- [OPERATE-AUDIT.md](OPERATE-AUDIT.md): generated, do not edit; every setting, capability and flag with its GUI column and best standard, from `tools/operate-audit.mojo` over `settings.toml` and `operate-capabilities.toml`.
- [kernel-facts/](kernel-facts/amar_apply_penalties.md): generated, do not edit; one fact file per `amar_*` kernel, from `tools/kernel-facts.sh` (listed in full below).
- The README configuration table is generated from the `settings.toml` summaries by `.work/settings-check --readme`.

## This lane: settings and docs

- [design/settings-lane.md](design/settings-lane.md): the contract of lane settings: every setting explained and in the GUI, the data format, the server routes, the docs and skill rules.
- [settings-api.md](settings-api.md): the `/v1/settings` routes and the saved-file formats; read before calling the settings API or the supervisor.
- [lanes/2026-12-02-settings/data.md](lanes/2026-12-02-settings/data.md): report of task data: summaries, defaults and new entries.
- [lanes/2026-12-02-settings/tooling.md](lanes/2026-12-02-settings/tooling.md): report of task tooling: the generator, the audit, the ci steps and the face.
- [lanes/2026-12-02-settings/server.md](lanes/2026-12-02-settings/server.md): report of task server: the routes, the supervisor and the apply check.
- [lanes/2026-12-02-settings/gui.md](lanes/2026-12-02-settings/gui.md): report of task gui: the settings page and its checks in a browser.
- [lanes/2026-12-02-settings/docs.md](lanes/2026-12-02-settings/docs.md): report of task docs: link, archive and index counts, the skill check.
- [lanes/2026-12-02-settings-report.md](lanes/2026-12-02-settings-report.md): the lane report: status per goal, every check with its result, what the review changed, open items, merge notes.
- [lanes/2026-12-02-features-gui-docs-report.md](lanes/2026-12-02-features-gui-docs-report.md): features lane GUI/docs report: Lab panel browser check receipts.
- [lanes/2026-12-02-features-loop-report.md](lanes/2026-12-02-features-loop-report.md): features lane loop report: T2 features in the dense engine, done-check results.
- [lanes/2026-12-02-features-sample-report.md](lanes/2026-12-02-features-sample-report.md): features lane sample report: logit shaping checks, cost table, open items.
- [lanes/2026-12-02-xfuse-t1-report.md](lanes/2026-12-02-xfuse-t1-report.md): xfuse T1 report: coordinator and bridge trainer with real-engine receipts.
- [lanes/2026-12-02-xfuse-t2-report.md](lanes/2026-12-02-xfuse-t2-report.md): xfuse T2 report.
- [lanes/2026-12-02-xfuse-t4-report.md](lanes/2026-12-02-xfuse-t4-report.md): xfuse T4 report.
- [lanes/2026-12-02-xfuse-t5-report.md](lanes/2026-12-02-xfuse-t5-report.md): xfuse T5 report and smoke receipt.

- [2026-12-08-port-q4x-host-merge.md](2026-12-08-port-q4x-host-merge.md): port/q4x-host merge conflict resolution report.

## Lane easy (merged 2026-12-02)

- [lanes/2026-12-02-easy-report.md](lanes/2026-12-02-easy-report.md): lane-easy report: from clone to first token (plain GGUF serve, doctor, pull, modes, container).
- [plans/2026-12-02-easy-use.md](plans/2026-12-02-easy-use.md): the plan of lane-easy: easy use, from clone to first token.
- [plans/2026-12-02-baro-templates.md](plans/2026-12-02-baro-templates.md): plan: every imported model ships a mojo-baro chat template and system prompt.
- [plans/2026-12-02-mcp-connect.md](plans/2026-12-02-mcp-connect.md): plan: connect any MCP server to mojo-baro in one step.
- [plans/2026-12-02-parity.md](plans/2026-12-02-parity.md): plan: parity pass for docs, skills, Brain, brainnet and HOWTO-AI after the lane merges.

## design/: design docs

- [design/CPU-BACKEND.md](design/CPU-BACKEND.md): CPU backend design (2026-10-07)
- [design/agent-engine-2026-09.md](design/agent-engine-2026-09.md): baro agent engine: design (2026-09-08)
- [design/features-lane.md](design/features-lane.md): the features lane wire contract and five-task split (2026-12-02)
- [design/gpu-efficiency.md](design/gpu-efficiency.md): GPU and token efficiency plan (2026-09-16)
- [design/grammar-spec.md](design/grammar-spec.md): Grammar-constrained speculative decoding (JSON lane item 3)
- [design/moe-persistent-kernel.md](design/moe-persistent-kernel.md): R6 design: the qwen35moe persistent token kernel (2026-09-15, not built)
- [design/multi-session-serve.md](design/multi-session-serve.md): Multi-session serve (street-sim AI lab), 2026-11-06
- [design/settings-lane.md](design/settings-lane.md): Lane settings: every setting explained, every setting in the GUI
- [design/xfuse.md](design/xfuse.md): cross-family fuse interface spec: coordinator, presets, members, channels (2026-12-02)

## plans/: dated plans and preregistrations (2026-11 to 2026-12)

- [metis-bringup-2026-12-10.md](metis-bringup-2026-12-10.md): Metis bringup worktree proof (2026-12-10): spark GGUF-metadata shape fix, partial proof, not merged.
- [plans/2026-11-16-decode-speed-levers.md](plans/2026-11-16-decode-speed-levers.md): Plan: decode speed per token, levers 1-6 (2026-11-16, boss-run, minimum LOC)
- [plans/2026-11-16-latent-handoff-product.md](plans/2026-11-16-latent-handoff-product.md): Plan: shared state store and agent features (#8 #9 #4 #5 #7 #11), 2026-11-16
- [plans/2026-11-16-overnight-jobs.md](plans/2026-11-16-overnight-jobs.md): Overnight jobs (Mario's orders, 2026-11-16), run in this order
- [plans/2026-11-19-invented-methods.md](plans/2026-11-19-invented-methods.md): Plan: four invented training methods for the 63M trainer (build only, no GPU runs)
- [plans/2026-11-19-metis-proto2-prereg.md](plans/2026-11-19-metis-proto2-prereg.md): Metis prototype 2: compact template + real tool rows (prereg, frozen before any run)
- [plans/qwen4-loop-adapter-tuning.md](plans/qwen4-loop-adapter-tuning.md): Qwen4 loop adapter tuning plan and gates.
- [plans/2026-11-19-spark-qwen3-prereg.md](plans/2026-11-19-spark-qwen3-prereg.md): spark: qwen3 (per-head q/k RMS-norm) for Metis, prereg
- [plans/2026-11-20-metis-400m-prereg.md](plans/2026-11-20-metis-400m-prereg.md): Metis 400M-token round (prereg, frozen before any run)
- [plans/2026-11-20-metis-next-run.md](plans/2026-11-20-metis-next-run.md): Metis next run: power, FLOPs, quality (investigation 2026-11-20, after the 400M round)
- [plans/2026-11-20-tokv3-prereg.md](plans/2026-11-20-tokv3-prereg.md): Tokenizer v3: vocabulary size, frozen before the step-time probe (2026-11-20)
- [plans/2026-11-21-metis-kaggle-k5k6-prereg.md](plans/2026-11-21-metis-kaggle-k5k6-prereg.md): Prereg addition: Kaggle arms K5 / K6, faithful sleep (2026-11-21)
- [plans/2026-11-21-metis-kaggle-prereg.md](plans/2026-11-21-metis-kaggle-prereg.md): Prereg: Metis on Kaggle (lane metis-kaggle), 2026-11-21
- [plans/2026-11-21-metis-kern2-prereg.md](plans/2026-11-21-metis-kern2-prereg.md): metis-kern part 2, K1: predictions frozen before the first run (2026-11-21)
- [plans/2026-11-21-metis-sleep-loop.md](plans/2026-11-21-metis-sleep-loop.md): Metis sleep loop: the full cycle of arXiv 2606.03979 Figure 1 (plan, 2026-11-21)
- [plans/2026-11-21-metis-sleep-prereg.md](plans/2026-11-21-metis-sleep-prereg.md): Prereg: Metis sleep round (wake -> consolidate -> dream -> gate), 2026-11-21
- [plans/2026-11-21-metis-tokx-prereg.md](plans/2026-11-21-metis-tokx-prereg.md): Prereg 2026-11-21: Metis 72.6M on tokenizer x4096 (BPE across spaces) and its K1 kernels, same text as the 400M round
- [plans/2026-11-21-tool-parity-prereg.md](plans/2026-11-21-tool-parity-prereg.md): Prereg: Metis tool parity, host columns (lane tool-parity, 2026-11-21)
- [plans/2026-11-22-metis-ncm-prereg.md](plans/2026-11-22-metis-ncm-prereg.md): Metis block-NCM, F-series prereg (2026-11-22, each F frozen before its run)
- [plans/2026-11-22-metis-overnight.md](plans/2026-11-22-metis-overnight.md): Metis overnight round, 2026-11-22 (Mario's brief, boss pane runs alone)
- [plans/2026-11-22-metis-p1-prereg.md](plans/2026-11-22-metis-p1-prereg.md): Metis P1: continued pretraining on 1.1B fresh tokens, prereg (2026-11-22, frozen before the first update)
- [plans/2026-11-22-metis-sleep-surgery-dreams.md](plans/2026-11-22-metis-sleep-surgery-dreams.md): Plan: Metis sleep round 2, neuron surgery + dream manipulation, target phone tools (2026-11-22)
- [plans/2026-11-22-metis-sleep-surgery-prereg.md](plans/2026-11-22-metis-sleep-surgery-prereg.md): Prereg: Metis sleep round 2 (surgery + dream arms, phone tools), frozen 2026-11-22 before any arm runs
- [plans/2026-11-22-metis-twin-kv-prereg.md](plans/2026-11-22-metis-twin-kv-prereg.md): Prereg: Metis twins, KV handoff with roles (frozen before any S2 run)
- [plans/2026-11-23-metis-self-star-prereg.md](plans/2026-11-23-metis-self-star-prereg.md): Metis self-STaR: rationalized failure dreams (prereg, 2026-11-23)
- [plans/2026-11-23-metis-sleep-nights-prereg.md](plans/2026-11-23-metis-sleep-nights-prereg.md): Metis consecutive sleep nights (prereg, 2026-11-23)
- [plans/2026-11-23-metis-sleep-sweep-prereg.md](plans/2026-11-23-metis-sleep-sweep-prereg.md): Metis sleep recipe sweep on the night-2 corpus (prereg, 2026-11-23)
- [plans/2026-11-23-metis-soup-prereg.md](plans/2026-11-23-metis-soup-prereg.md): Metis model soup of tonight's arms (prereg, 2026-11-23)
- [plans/2026-11-23-metis-tok4-prereg.md](plans/2026-11-23-metis-tok4-prereg.md): Metis tokenizer v4 (prereg, 2026-11-23)
- [plans/2026-11-24-metis2-night-todo.md](plans/2026-11-24-metis2-night-todo.md): Metis 2 night (2026-11-24, 6 h, Mario asleep): todo, ticked as work lands
- [plans/2026-11-24-metis2-prereg.md](plans/2026-11-24-metis2-prereg.md): Metis 2 (prereg, 2026-11-24, frozen before the first update)
- [plans/2026-11-28-reflex.md](plans/2026-11-28-reflex.md): Plan and lane brief: reflex (mojo-baro + mojo-neuron, 2026-11-28)
- [plans/2026-11-30-fusion-program.md](plans/2026-11-30-fusion-program.md): Multi-model fusion program (2026-11-30)
- [plans/2026-12-02-cross-family-fusion.md](plans/2026-12-02-cross-family-fusion.md): Cross-family fusion with latent talk, from the GUI (2026-12-02)

## lanes/: one brief and one report per lane, newest last

- [lanes/2026-11-09-fsm-fixes.md](lanes/2026-11-09-fsm-fixes.md): Fix all 49 implicit state machines: two lanes (2026-11-09)
- [lanes/2026-11-09-mojo-front.md](lanes/2026-11-09-mojo-front.md): Mojo front, round 1: the core path (2026-11-09)
- [lanes/2026-11-10-cpu-tier.md](lanes/2026-11-10-cpu-tier.md): Lane plan: CPU tier (item `cpu-tier`, dispatched 2026-11-10)
- [lanes/2026-11-10-next-steps.md](lanes/2026-11-10-next-steps.md): Plan: next steps after the fix round and the CPU tier (2026-11-10, NOT STARTED)
- [lanes/2026-11-12-docs-sync-brief.md](lanes/2026-11-12-docs-sync-brief.md): Brief: docs sync after rdna4-epi and F3-F5 (sonnet, effort medium, M)
- [lanes/2026-11-12-docs-sync-report.md](lanes/2026-11-12-docs-sync-report.md): Report: docs sync after rdna4-epi and F3-F5
- [lanes/2026-11-12-face-F0-report.md](lanes/2026-11-12-face-F0-report.md): Lane F0 report (imkit face shell), 2026-11-12
- [lanes/2026-11-12-face-F1-report.md](lanes/2026-11-12-face-F1-report.md): Lane F1 report (face-chat), 2026-11-12
- [lanes/2026-11-12-face-F2-report.md](lanes/2026-11-12-face-F2-report.md): Lane F2 report (face-dash), 2026-11-12
- [lanes/2026-11-12-face-F3-report.md](lanes/2026-11-12-face-F3-report.md): F3 report: settings schema (2026-11-12)
- [lanes/2026-11-12-face-F4-report.md](lanes/2026-11-12-face-F4-report.md): F4 report: settings tabs + help (2026-11-12, branch lane-F4)
- [lanes/2026-11-12-face-F5-report.md](lanes/2026-11-12-face-F5-report.md): Lane F5 report: presets + apply plan (IMPLEMENTED, gate passing)
- [lanes/2026-11-12-face-plan.md](lanes/2026-11-12-face-plan.md): Plan: the imkit face (Round A), 2026-11-12
- [lanes/2026-11-12-face-settings-plan.md](lanes/2026-11-12-face-settings-plan.md): Plan: face settings tabs, presets, apply (2026-11-12)
- [lanes/2026-11-12-rdna4-epi-plan.md](lanes/2026-11-12-rdna4-epi-plan.md): Plan: finish lane rdna4-epi (remaining steps, cold start)
- [lanes/2026-11-12-rdna4-epilogue-brief.md](lanes/2026-11-12-rdna4-epilogue-brief.md): Brief: RDNA4 accumulator epilogues + gfx12-layout emulation on gfx1100 (fable, effort high)
- [lanes/2026-11-12-rdna4-epilogue-report.md](lanes/2026-11-12-rdna4-epilogue-report.md): Report: lane rdna4-epi (gfx12 accumulator rows, emulated on gfx1100)
- [lanes/2026-11-12-rdna4-skill-brief.md](lanes/2026-11-12-rdna4-skill-brief.md): Brief: build the rdna4-isa and rdna4-port skills (Sonnet, effort high)
- [lanes/2026-11-12-rdna4-skill-report.md](lanes/2026-11-12-rdna4-skill-report.md): Report: rdna4-isa and rdna4-port skills (2026-11-12)
- [lanes/2026-11-12-wmma-diag-brief.md](lanes/2026-11-12-wmma-diag-brief.md): Brief: WMMA failure diagnostics in test_wmma_rdna34 (codex, effort medium, S)
- [lanes/2026-11-12-wmma-diag-report.md](lanes/2026-11-12-wmma-diag-report.md): Report: WMMA failure diagnostics in test_wmma_rdna34 (it prints up to eight wrong cells with their reference coordinates)
- [lanes/2026-11-13-F5-codex-brief.md](lanes/2026-11-13-F5-codex-brief.md): Brief: finish F5 (presets UI, Apply, Model tab) (codex, effort medium, M)
- [lanes/2026-11-13-bge-embed-brief.md](lanes/2026-11-13-bge-embed-brief.md): Brief: bge-small as mojo-baro's standard embedder (sonnet, effort medium, L)
- [lanes/2026-11-13-bge-embed-report.md](lanes/2026-11-13-bge-embed-report.md): Lane report: bge-small as the standard embedder (lane-bge-embed, 2026-11-13)
- [lanes/2026-11-13-llm-skills-fanout-brief.md](lanes/2026-11-13-llm-skills-fanout-brief.md): Brief: model skills for the runnable bakes (sonnet, effort medium, M)
- [lanes/2026-11-13-llm-skills-fanout-report.md](lanes/2026-11-13-llm-skills-fanout-report.md): Report: model skills for the five runnable bakes (sonnet, 2026-11-13)
- [lanes/2026-11-13-llm-skills-pilot-brief.md](lanes/2026-11-13-llm-skills-pilot-brief.md): Brief: model skills pilot, one model end to end (sonnet, effort medium, M)
- [lanes/2026-11-13-llm-skills-pilot-report.md](lanes/2026-11-13-llm-skills-pilot-report.md): Report: model skills pilot, Qwythos-9B-v2 (sonnet, 2026-11-13)
- [lanes/2026-11-13-models-inventory-brief.md](lanes/2026-11-13-models-inventory-brief.md): Brief: ~/Models inventory, duplicates and ComfyUI usage (sonnet, effort medium, M) - READ ONLY
- [lanes/2026-11-13-models-inventory-report.md](lanes/2026-11-13-models-inventory-report.md): ~/Models inventory, duplicates and ComfyUI usage (2026-11-13)
- [lanes/2026-11-15-away-sonnet-brief.md](lanes/2026-11-15-away-sonnet-brief.md): Brief: away-run Sonnet lane (2026-11-15)
- [lanes/2026-11-15-away-sonnet-report.md](lanes/2026-11-15-away-sonnet-report.md): Report: away-run Sonnet lane (2026-11-15)
- [lanes/2026-11-15-code-fire-brief.md](lanes/2026-11-15-code-fire-brief.md): Brief: code-fire, mojo-baro as a two-layer neuron network (2026-11-15)
- [lanes/2026-11-15-code-fire-r2-brief.md](lanes/2026-11-15-code-fire-r2-brief.md): Brief: code-fire round 2, better synapses, act on findings in mojo-baro (2026-11-15)
- [lanes/2026-11-15-code-fire-r2-report.md](lanes/2026-11-15-code-fire-r2-report.md): code-fire round 2 report (2026-11-15)
- [lanes/2026-11-15-code-fire-report.md](lanes/2026-11-15-code-fire-report.md): code-fire report (2026-11-15)
- [lanes/2026-11-15-fewrow-report.md](lanes/2026-11-15-fewrow-report.md): Few-row q4 GEMV for the verify window: race report (2026-11-15)
- [lanes/2026-11-15-graph-refresh-brief.md](lanes/2026-11-15-graph-refresh-brief.md): Brief: refresh the codebase-memory graph of mojo-baro (2026-11-15)
- [lanes/2026-11-15-graph-refresh-report.md](lanes/2026-11-15-graph-refresh-report.md): Graph refresh report (2026-11-15)
- [lanes/2026-11-15-old-lanes-gate-brief.md](lanes/2026-11-15-old-lanes-gate-brief.md): Brief: rebase, gate and merge four old lanes (2026-11-15)
- [lanes/2026-11-15-retarget-models-brief.md](lanes/2026-11-15-retarget-models-brief.md): Brief: retarget tests after the ~/Models trim (2026-11-15)
- [lanes/2026-11-15-retarget-models-report.md](lanes/2026-11-15-retarget-models-report.md): Report: retarget after the ~/Models trim (2026-11-15, with addendum)
- [lanes/2026-11-16-ci-red-report.md](lanes/2026-11-16-ci-red-report.md): Report: fix the red `checks` workflow (lane-ci-red, 2026-11-16)
- [lanes/2026-11-16-dflash2-brief.md](lanes/2026-11-16-dflash2-brief.md): Brief: DFlash2 speculative decoding in mojo-baro (lane-dflash2, 2026-11-16)
- [lanes/2026-11-16-dflash2-handoff.md](lanes/2026-11-16-dflash2-handoff.md): Handoff: lane-dflash2 after D2d + D2c kernels (2026-11-16)
- [lanes/2026-11-16-dflash2-report.md](lanes/2026-11-16-dflash2-report.md): Report: DFlash2 speculative decoding (lane-dflash2, 2026-11-16)
- [lanes/2026-11-16-gemma4-attn-brief.md](lanes/2026-11-16-gemma4-attn-brief.md): Brief: gemma4 decode attention kernel for mojo-baro (2026-11-16)
- [lanes/2026-11-16-gemma4-attn-codex-audit.md](lanes/2026-11-16-gemma4-attn-codex-audit.md): Independent Codex audit of the gemma4 decode attention kernel (read-only, 2026-11-16): no MUST defect found for the shipped configurations
- [lanes/2026-11-16-gemma4-attn-codex-brief.md](lanes/2026-11-16-gemma4-attn-codex-brief.md): Brief: independent audit of the gemma4 decode attention kernel (Codex, read-only, 2026-11-16)
- [lanes/2026-11-16-gemma4-attn-report.md](lanes/2026-11-16-gemma4-attn-report.md): Report: gemma4 decode attention kernel (lane-gemma4-attn, 2026-11-16)
- [lanes/2026-11-16-gemma4-attn-review.md](lanes/2026-11-16-gemma4-attn-review.md): Review of kernels/gemma4_attn.mojo (main session, 2026-11-16, read-only audit of the uncommitted draft)
- [lanes/2026-11-16-gemma4-port-brief.md](lanes/2026-11-16-gemma4-port-brief.md): Brief: gemma4 (Forge-1 E2B) packer and dense-engine wiring (lane-gemma4-port, 2026-11-16)
- [lanes/2026-11-16-gemma4-port-report.md](lanes/2026-11-16-gemma4-port-report.md): Report: gemma4 (Forge-1 E2B) packer and dense-engine wiring (lane-gemma4-port, 2026-11-16)
- [lanes/2026-11-16-kdefault-report.md](lanes/2026-11-16-kdefault-report.md): Speculation default: MTP k=7 on the FEWROW build vs today's k=2 (2026-11-16)
- [lanes/2026-11-16-local-jobs-brief.md](lanes/2026-11-16-local-jobs-brief.md): Brief: local models on real mojo-baro jobs (overnight, 2026-11-16)
- [lanes/2026-11-16-local-jobs-report.md](lanes/2026-11-16-local-jobs-report.md): Local models on real mojo-baro jobs: report (2026-11-16)
- [lanes/2026-11-16-megawin27-brief.md](lanes/2026-11-16-megawin27-brief.md): Brief: make the window megakernel fast at 27B (amar_mega_window), then extend it to 8 rows
- [lanes/2026-11-16-mtp-dflash2-hybrid-brief.md](lanes/2026-11-16-mtp-dflash2-hybrid-brief.md): Brief: MTP + DFlash2 hybrid speculation, investigation only (2026-11-16)
- [lanes/2026-11-16-nerkyor-vs-forge-brief.md](lanes/2026-11-16-nerkyor-vs-forge-brief.md): Brief: nerkyor Qwen3.8-27B in the engine, then score it against Forge-gemma4 E2B (2026-11-16)
- [lanes/2026-11-16-nerkyor-vs-forge-prereg.md](lanes/2026-11-16-nerkyor-vs-forge-prereg.md): Prereg: model A on the engine, S2 agreement bar and S3 predictions (frozen 2026-11-16, before any agreement or speed run)
- [lanes/2026-11-16-nerkyor-vs-forge-report.md](lanes/2026-11-16-nerkyor-vs-forge-report.md): Report: nerkyor Qwen3.8-27B vs Forge-gemma4 E2B (lane nerkyor-vs-forge, 2026-11-16)
- [lanes/2026-11-16-turbo-roundA-prereg.md](lanes/2026-11-16-turbo-roundA-prereg.md): turbo_rows round A: preregistration (2026-11-16)
- [lanes/2026-11-16-verify8-astra-brief.md](lanes/2026-11-16-verify8-astra-brief.md): Brief: why is the 8-row q4 GEMM half the bandwidth of the 1-row GEMV? (investigate + recommend)
- [lanes/2026-11-16-verify8-astra-report.md](lanes/2026-11-16-verify8-astra-report.md): Verify8: keep transposed weights; 800 GB/s is still unproved
- [lanes/2026-11-16-verify8-report.md](lanes/2026-11-16-verify8-report.md): verify8: why the DFlash2 verify window is slow (2026-11-16)
- [lanes/2026-11-20-metis-kern-report.md](lanes/2026-11-20-metis-kern-report.md): Metis kernels: report, part 1 of the brief (lane-metis-kern, 2026-11-20)
- [lanes/2026-11-20-spimp-report.md](lanes/2026-11-20-spimp-report.md): Lane spimp: spark implants hook passes on binaries rebuilt from the commit
- [lanes/2026-11-20-tokv3-report.md](lanes/2026-11-20-tokv3-report.md): Metis tokenizer v3: report (lane-tokv3, 2026-11-20)
- [lanes/2026-11-21-eval-flake-report.md](lanes/2026-11-21-eval-flake-report.md): Lane eval-flake report (2026-11-21): the q4096k1 eval-only NaN and page fault
- [lanes/2026-11-21-metis-kern-part2-report.md](lanes/2026-11-21-metis-kern-part2-report.md): Metis kernels: report, part 2 of the brief (lane-metis-kern, 2026-11-21)
- [lanes/2026-11-21-moe-paging-answer-w04.md](lanes/2026-11-21-moe-paging-answer-w04.md): Answers to w04 (moe-paging mobile), from lane moe-paging w0X:p8, 2026-11-21
- [lanes/2026-11-21-moe-paging-prereg.md](lanes/2026-11-21-moe-paging-prereg.md): Prereg: expert paging arms on q4x (lane moe-paging, 2026-11-21)
- [lanes/2026-11-21-moe-paging-report.md](lanes/2026-11-21-moe-paging-report.md): Report: MoE expert paging on q4x (lane moe-paging, 2026-11-21)
- [lanes/2026-11-21-sleep-trainer-report.md](lanes/2026-11-21-sleep-trainer-report.md): Lane sleep-trainer report (2026-11-21)
- [lanes/2026-11-21-sleep-trainer-review.md](lanes/2026-11-21-sleep-trainer-review.md): Review request: lane sleep-trainer (2026-11-21)
- [lanes/2026-11-21-tool-parity-report.md](lanes/2026-11-21-tool-parity-report.md): Lane tool-parity report (2026-11-21)
- [lanes/2026-11-22-metis-twin-report.md](lanes/2026-11-22-metis-twin-report.md): Lane metis-twin (2026-11-22): two Metis models in one spark process, KV handoff
- [lanes/2026-11-23-ratdream-overnight-brief.md](lanes/2026-11-23-ratdream-overnight-brief.md): Overnight lane: STaR rationale dreams for Metis (2026-11-23, about 6 h)
- [lanes/2026-11-24-metis-overnight-report.md](lanes/2026-11-24-metis-overnight-report.md): Metis overnight report (2026-11-23 night)
- [lanes/2026-11-24-metis2-report.md](lanes/2026-11-24-metis2-report.md): Metis 2 night report (2026-11-24)
- [lanes/2026-11-24-tok4-agy-brief.md](lanes/2026-11-24-tok4-agy-brief.md): Lane tok4-agy (agy, Gemini 3.8 Flash High): partner of the codex tok4 lane
- [lanes/2026-11-24-tok4-agy-report.md](lanes/2026-11-24-tok4-agy-report.md): Metis 2 tokenizer report: partner lane tok4-agy
- [lanes/2026-11-24-tok4-astra-brief.md](lanes/2026-11-24-tok4-astra-brief.md): Lane tok4 (codex, gpt-6.2-astra): Metis tokenizer v4, about 4 h
- [lanes/2026-11-24-tok4-report.md](lanes/2026-11-24-tok4-report.md): Metis 2 tokenizer CPU trial (lane tok4, 2026-11-24): candidate c4-a8 at V 12288, 19.07% fewer ids on app calls; model quality unverified
- [lanes/2026-11-25-renovate-brief.md](lanes/2026-11-25-renovate-brief.md): Lane renovate: hardcore polish of mojo-baro (bugs, debloat, dead code, optimise)
- [lanes/2026-11-25-renovate-report.md](lanes/2026-11-25-renovate-report.md): Lane renovate report (2026-11-25)
- [lanes/2026-11-25-tokup-brief.md](lanes/2026-11-25-tokup-brief.md): Lane tokup: mojo-baro tokenizer upgrade (speed, coverage, gate, one tokenizer)
- [lanes/2026-11-25-tokup-report.md](lanes/2026-11-25-tokup-report.md): Lane tokup report: the tokenizer had a 100-second encode nobody had measured
- [lanes/2026-11-25-verify8-r2-brief.md](lanes/2026-11-25-verify8-r2-brief.md): Lane verify8-r2: 27B q4 verify step at full bandwidth
- [lanes/2026-11-25-verify8-r2-report.md](lanes/2026-11-25-verify8-r2-report.md): verify8-r2: 27B q4 verify step at full bandwidth (2026-11-25)
- [lanes/gtt-report.md](lanes/gtt-report.md): Report of lane gtt: the engine warns when GTT grows past a threshold and exits 3 under `BARO_GTT_REFUSE=1`
- [lanes/moeprefill-report.md](lanes/moeprefill-report.md): Report of lane moeprefill: the next kernel lever on the MoE tier prefill and the kq dense prefill, from traces
- [lanes/neuron-report.md](lanes/neuron-report.md): Report of lane neuron (R3 neuron hops, falsifier first); numbers are in `miniagi/latent/RECEIPTS-neuron.md`
- [lanes/realdata-report.md](lanes/realdata-report.md): Report of lane realdata: family hold-out script and an arithmetic task with a Mojo checker, `miniagi/latent` only
- [lanes/renovate/bench.md](lanes/renovate/bench.md): Renovate part report for `bench/`: bugs, dead code and debloat, with the skills loaded and the proofs
- [lanes/renovate/docs-ci.md](lanes/renovate/docs-ci.md): Renovate part report for docs and ci: the md-link script count before and after (37 dead links to 31)
- [lanes/renovate/embed-face.md](lanes/renovate/embed-face.md): Renovate part report for `embed/` and `face/`: dead-code claims proved by `git grep`
- [lanes/renovate/engine-host.md](lanes/renovate/engine-host.md): Renovate part report for the serve engine host code (not window, tokenizer or front)
- [lanes/renovate/kernels.md](lanes/renovate/kernels.md): Renovate part report for `kernels/*.mojo` except the live lane files: dead code and comments only
- [lanes/renovate/latentos-miniagi.md](lanes/renovate/latentos-miniagi.md): Renovate part report for `latentos/`, `miniagi/` and `ncm/`
- [lanes/renovate/parsers.md](lanes/renovate/parsers.md): Renovate part report for the parsers, with one start-up CPU number
- [lanes/renovate/platform.md](lanes/renovate/platform.md): Renovate part report for `cpu/ phone/ aio/ shim/ systemd/ scripts/ lab/ profiles/ skills/`
- [lanes/renovate/serve-front.md](lanes/renovate/serve-front.md): Renovate part report for `serve/front`: dead code proved by name counts over the repo
- [lanes/renovate/tools.md](lanes/renovate/tools.md): Renovate part report for `tools/`: dead code proved with `git grep -w` over the repo
- [lanes/rowbw-loaded.md](lanes/rowbw-loaded.md): Lane rowbw: loaded before the plan (2026-11-02)
- [lanes/rowbw-report.md](lanes/rowbw-report.md): Lane rowbw: window GEMV rows toward 700 GB/s (Qwen3.8-27B Turbo, spec k = 2, q4 pack)
- [lanes/turbobake-report.md](lanes/turbobake-report.md): Report of lane turbobake: the self-describing bake of the Qwen3.8-27B Turbo coder gguf; `tools/baro verify` PASS
- [lanes/turbokernel-loaded.md](lanes/turbokernel-loaded.md): Lane turbokernel: mandatory skills and protocols, as loaded on 2026-11-02
- [lanes/turbokernel-report.md](lanes/turbokernel-report.md): Lane turbokernel: decode kernel for Qwen3.8-27B Turbo (qwen35, Q4_K_M, MTP)
- [lanes/2026-12-05-q4x-35b.md](lanes/2026-12-05-q4x-35b.md): Q4X-35B lane notes

## releases/: release notes

- [releases/v0.1.0.md](releases/v0.1.0.md): 2026-09-24, commit `5c478a6`: first release; checkpoints you can fork, share and ship (`POST /v1/checkpoints`)
- [releases/v0.2.0.md](releases/v0.2.0.md): 2026-09-24, commit `23456ae`: an own state codec with three tiers for checkpoints
- [releases/v0.3.0.md](releases/v0.3.0.md): 2026-09-24, commit `11412f4`: LatentOS zero-copy brain fork and resume of live GPU state (mint 5.05 ms, restore 3.95 ms)
- [releases/v0.4.0.md](releases/v0.4.0.md): marked Unreleased: batched prefill speed gates on the RX 7900 XTX (10.1x at 1k, 8.5x at 8k)
- [releases/v0.5.0.md](releases/v0.5.0.md): 2026-10-12, commit `7b032bb`: dense 9B decode 2.4% faster, 148.80 tok/s_gen, same tokens
- [releases/v0.5.1.md](releases/v0.5.1.md): 2026-10-12, commit `eda9633`: JSON-schema requests honour their own top_p, top_k and min_p
- [releases/v0.5.10.md](releases/v0.5.10.md): 2026-10-14, commit `3e715e9`: `Q4X_STDIN=1` resident mode of the q4x engine
- [releases/v0.5.11.md](releases/v0.5.11.md): 2026-10-18, commit `ba3594c`: q4x speaks the baro-serve line protocol under `BARO_SERVE=1`
- [releases/v0.5.2.md](releases/v0.5.2.md): 2026-10-12, commit `512dcd1`: the spark engine builds on Mojo 1.1; retracted in v0.5.3 (its 59 of 66 came from all-zero logits)
- [releases/v0.5.3.md](releases/v0.5.3.md): 2026-10-12, commit `7ac92ed`: the correction of v0.5.2
- [releases/v0.5.4.md](releases/v0.5.4.md): 2026-10-12, commit `e5f6bf1`: bakes build their weight pack with the Mojo packer, 1.2 to 2.5 times faster
- [releases/v0.5.5.md](releases/v0.5.5.md): 2026-10-12, commit `5260822`: the RegesCore-35B MoE bake verifies and serves through `tools/baro serve`
- [releases/v0.5.6.md](releases/v0.5.6.md): 2026-10-12, commit `e1124de`: the Qwen3.8-Flash-Next engine decodes 6.6% faster (22.07 to 20.71 ms/token)
- [releases/v0.5.7.md](releases/v0.5.7.md): 2026-10-12, commit `1d313df`: `POST /v1/ipc/fork` and `/v1/ipc/turn` relay a LatentHeader between two fronts
- [releases/v0.5.8.md](releases/v0.5.8.md): 2026-10-12, commit `18874b8`: `BARO_WEIGHTS_EXPORT` loads the pack into an IPC-exportable allocation
- [releases/v0.5.9.md](releases/v0.5.9.md): 2026-10-12, commit `fcfa7fb`: `BARO_EMBD_HOST=1` keeps `token_embd` in mapped pinned host memory
- [releases/v0.6.0.md](releases/v0.6.0.md): 2026-11-08, public snapshot `publish-2026-11-08`: one engine serves many sessions (`baro-serve --parallel N`)

## articles/: the five public articles

- [articles/01-beating-llamacpp-on-rdna3.md](articles/01-beating-llamacpp-on-rdna3.md): A from-scratch Mojo engine decodes a 9B model at 134 tok/s on a 7900 XTX: 1.2x llama.cpp, bit-identical
- [articles/02-megakernel-persistent-decode.md](articles/02-megakernel-persistent-decode.md): One persistent kernel for a whole decode step on RDNA3: +22%, and a wrong barrier size took the desktop down first
- [articles/03-benchmark-protocol-red-team.md](articles/03-benchmark-protocol-red-team.md): Our perf gate was gameable four ways; deleting one GPU sync passed it at +63%
- [articles/04-dead-ends-with-numbers.md](articles/04-dead-ends-with-numbers.md): Five things that did not work on RDNA3, with the receipt for each
- [articles/05-grammar-pda-and-ruler.md](articles/05-grammar-pda-and-ruler.md): Tool calls that always parse in 11 microseconds: and "effective context" turns out to be a per-task number, not a per-model one

## Models, research, reports, receipts, provenance, cards

- [cards/README.md](cards/README.md): Model cards of the Metis versions and the command that makes a new one (`amarbaro-card new model-card`)
- [ideas/2026-11-16-innovation-ideas.md](ideas/2026-11-16-innovation-ideas.md): Innovation ideas for mojo-baro (2026-11-16)
- [models/orcasaq-2-27b.md](models/orcasaq-2-27b.md): Model settings card: OrcaSAQ-2-Cyber-27B-Uncensored (2026-10-17)
- [models/qwen38-27b-obliterated.md](models/qwen38-27b-obliterated.md): Model settings card: Qwen3.8-27B-OBLITERATED (2026-10-18)
- [provenance/freivalds.md](provenance/freivalds.md): Provenance: Freivalds integer-GEMM check (`kernels/freivalds.mojo`)
- [provenance/gemma4.md](provenance/gemma4.md): Provenance: gemma4 (Forge-1 E2B) in mojo-baro
- [rdna4/README.md](rdna4/README.md): RDNA4 (gfx1200, gfx1201): builds and the accumulator rows are ported, no gfx12 card has run any of it
- [receipts/face-F0/run-tests-receipts/run-tests-state-gates-checkpoint-api.md](receipts/face-F0/run-tests-receipts/run-tests-state-gates-checkpoint-api.md): PASS lines of the checkpoint API gate from the face F0 run-tests
- [receipts/face-F0/run-tests-receipts/run-tests-state-gates-ckpt-s4-api-f32.md](receipts/face-F0/run-tests-receipts/run-tests-state-gates-ckpt-s4-api-f32.md): PASS lines of the ckpt-s4 checkpoint API gate, f32 KV
- [receipts/face-F0/run-tests-receipts/run-tests-state-gates-ckpt-s4-api-i8.md](receipts/face-F0/run-tests-receipts/run-tests-state-gates-ckpt-s4-api-i8.md): PASS lines of the ckpt-s4 checkpoint API gate, int8 KV
- [receipts/face-F0/run-tests-receipts/run-tests-turn.md](receipts/face-F0/run-tests-receipts/run-tests-turn.md): PASS lines of the turn API gate on server A
- [reports/2026-11-28-reflex.md](reports/2026-11-28-reflex.md): Reflex: the engine stops its own runaway loops (2026-11-28)
- [research/2026-11-16-mtp-dflash2-hybrid.md](research/2026-11-16-mtp-dflash2-hybrid.md): Investigation: MTP + DFlash2 Hybrid Speculation on nerkyor Qwen3.8-27B, RX 7900 XTX

## kernel-facts/: one generated fact file per kernel (generated, do not edit)

- [kernel-facts/amar_apply_penalties.md](kernel-facts/amar_apply_penalties.md): `amar_apply_penalties`: source `kernels/sample.mojo`, registry apply_penalties_k, VGPR 8, spills none measured
- [kernel-facts/amar_argmax_final.md](kernel-facts/amar_argmax_final.md): `amar_argmax_final`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_argmax_part.md](kernel-facts/amar_argmax_part.md): `amar_argmax_part`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_argmax_pos.md](kernel-facts/amar_argmax_pos.md): `amar_argmax_pos`: source `kernels/elementwise.mojo`, registry argmax_k, argmax_d, VGPR 19, spills none measured
- [kernel-facts/amar_argmax_row.md](kernel-facts/amar_argmax_row.md): `amar_argmax_row`: source `kernels/elementwise.mojo`, registry kernels/test_elementwise.mojo, kernels/test_sample.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_attn_decode_gqa.md](kernel-facts/amar_attn_decode_gqa.md): `amar_attn_decode_gqa`: source `kernels/attn.mojo`, registry kernels/test_attn_gqa.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_attn_decode.md](kernel-facts/amar_attn_decode.md): `amar_attn_decode`: source `kernels/attn.mojo`, registry att_k, att_1, VGPR 38, spills none measured
- [kernel-facts/amar_attn_decode_swa_gated.md](kernel-facts/amar_attn_decode_swa_gated.md): `amar_attn_decode_swa_gated`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, kernels/test_spark_attn.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_attn_mla_decode.md](kernel-facts/amar_attn_mla_decode.md): `amar_attn_mla_decode`: source `kernels/attn.mojo`, registry serve/registry.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_attn_prefill.md](kernel-facts/amar_attn_prefill.md): `amar_attn_prefill`: source `kernels/attn.mojo`, registry attp_k, no ISA receipt, spills unknown
- [kernel-facts/amar_attn_prefill_wmma.md](kernel-facts/amar_attn_prefill_wmma.md): `amar_attn_prefill_wmma`: source `kernels/attn.mojo`, registry attpw_k, VGPR 219, spills none measured
- [kernel-facts/amar_attn_split_merge.md](kernel-facts/amar_attn_split_merge.md): `amar_attn_split_merge`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_attn_split_part.md](kernel-facts/amar_attn_split_part.md): `amar_attn_split_part`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_bias_add.md](kernel-facts/amar_bias_add.md): `amar_bias_add`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_cast_bf16.md](kernel-facts/amar_cast_bf16.md): `amar_cast_bf16`: source `kernels/ssm.mojo`, registry cast_m, cast_1, no ISA receipt, spills unknown
- [kernel-facts/amar_dattn_combine.md](kernel-facts/amar_dattn_combine.md): `amar_dattn_combine`: source `kernels/dattn.mojo`, registry dcomb_k, VGPR 24, spills none measured
- [kernel-facts/amar_dattn_exact.md](kernel-facts/amar_dattn_exact.md): `amar_dattn_exact`: source `kernels/dattn.mojo`, registry kernels/test_attn_block.mojo, kernels/dattn_harness.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_dattn_split.md](kernel-facts/amar_dattn_split.md): `amar_dattn_split`: source `kernels/dattn.mojo`, registry datt_k, VGPR 215, spills none measured
- [kernel-facts/amar_embed_lookup_f32.md](kernel-facts/amar_embed_lookup_f32.md): `amar_embed_lookup_f32`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_embed_lookup.md](kernel-facts/amar_embed_lookup.md): `amar_embed_lookup`: source `kernels/elementwise.mojo`, registry kernels/test_elementwise.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_embed_lookup_pos.md](kernel-facts/amar_embed_lookup_pos.md): `amar_embed_lookup_pos`: source `kernels/elementwise.mojo`, registry embed_k, embed1_k, embed_p, no ISA receipt, spills unknown
- [kernel-facts/amar_gate_mul_cast.md](kernel-facts/amar_gate_mul_cast.md): `amar_gate_mul_cast`: source `kernels/attn.mojo`, registry gmul_k, gmul_p, VGPR 9, spills none measured
- [kernel-facts/amar_gate_mul.md](kernel-facts/amar_gate_mul.md): `amar_gate_mul`: source `kernels/attn.mojo`, registry kernels/test_attn_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_gemv_kq_gateup.md](kernel-facts/amar_gemv_kq_gateup.md): `amar_gemv_kq_gateup`: source `kernels/gemv_kq.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_gemv_kq.md](kernel-facts/amar_gemv_kq.md): `amar_gemv_kq`: source `kernels/gemv_kq.mojo`, registry serve/spark.mojo, bench/gemv-kq-att.mojo, bench/gemv-kq-rows.mojo, kernels/test_gemv_kq.mojo, kernels/test_kq_prefill_gemm.mojo, VGPR 80, spills none measured
- [kernel-facts/amar_gemv_kq_splitk.md](kernel-facts/amar_gemv_kq_splitk.md): `amar_gemv_kq_splitk`: source `kernels/gemv_kq.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_gemv_q8.md](kernel-facts/amar_gemv_q8.md): `amar_gemv_q8`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_graft_mean.md](kernel-facts/amar_graft_mean.md): `amar_graft_mean`: source `kernels/elementwise.mojo`, registry graft_mean_k, VGPR 5, spills none measured
- [kernel-facts/amar_head_rmsnorm.md](kernel-facts/amar_head_rmsnorm.md): `amar_head_rmsnorm`: source `kernels/attn.mojo`, registry hrms_q, hrms_kv, hrms_qp, hrms_kvp, VGPR 12, spills none measured
- [kernel-facts/amar_head_rmsnorm_mrope.md](kernel-facts/amar_head_rmsnorm_mrope.md): `amar_head_rmsnorm_mrope`: source `kernels/vision.mojo`, registry hrr_q_m, hrr_kv_m, no ISA receipt, spills unknown
- [kernel-facts/amar_head_rmsnorm_rope.md](kernel-facts/amar_head_rmsnorm_rope.md): `amar_head_rmsnorm_rope`: source `kernels/attn.mojo`, registry hrr_q, hrr_kv, no ISA receipt, spills unknown
- [kernel-facts/amar_inject_rows.md](kernel-facts/amar_inject_rows.md): `amar_inject_rows`: source `kernels/vision.mojo`, registry inject_p, no ISA receipt, spills unknown
- [kernel-facts/amar_kv4_unpack.md](kernel-facts/amar_kv4_unpack.md): `amar_kv4_unpack`: source `kernels/state.mojo`, registry serve/engine.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_kv6_decode.md](kernel-facts/amar_kv6_decode.md): `amar_kv6_decode`: source `kernels/state.mojo`, registry serve/engine.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_kv_append2.md](kernel-facts/amar_kv_append2.md): `amar_kv_append2`: source `kernels/attn.mojo`, registry append2_k, no ISA receipt, spills unknown
- [kernel-facts/amar_kv_append.md](kernel-facts/amar_kv_append.md): `amar_kv_append`: source `kernels/attn.mojo`, registry append_k, append_1, append_p, VGPR 3, spills none measured
- [kernel-facts/amar_matmul_dbuf.md](kernel-facts/amar_matmul_dbuf.md): `amar_matmul_dbuf`: source `kernels/matmul_dbuf.mojo`, registry bench/bench.mojo, bench/bench_decode.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_lds_q4.md](kernel-facts/amar_matmul_lds_q4.md): `amar_matmul_lds_q4`: source `kernels/matmul_mmq.mojo`, registry bench/bench_prefill_abl.mojo, kernels/test_mmq.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_ldst.md](kernel-facts/amar_matmul_ldst.md): `amar_matmul_ldst`: source `kernels/matmul_ldst.mojo`, registry bench/bench.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_naive.md](kernel-facts/amar_matmul_naive.md): `amar_matmul_naive`: source `kernels/matmul.mojo`, registry bench/bench.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_pipe.md](kernel-facts/amar_matmul_pipe.md): `amar_matmul_pipe`: source `kernels/matmul_pipe.mojo`, registry bench/bench.mojo, bench/bench_decode.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_prefill_kq.md](kernel-facts/amar_matmul_prefill_kq.md): `amar_matmul_prefill_kq`: source `kernels/matmul_prefill_kq.mojo`, registry bench/bench_kq_prefill.mojo, kernels/test_kq_prefill_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_prefill_lds.md](kernel-facts/amar_matmul_prefill_lds.md): `amar_matmul_prefill_lds`: source `kernels/matmul_prefill_lds.mojo`, registry serve/registry.mojo, bench/bench_prefill.mojo, bench/bench_tile_sweep.mojo, kernels/test_prefill.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_prefill_q4.md](kernel-facts/amar_matmul_prefill_q4.md): `amar_matmul_prefill_q4`: source `kernels/matmul_prefill.mojo`, registry serve/registry.mojo, bench/bench_prefill.mojo, bench/bench_prefill_abl.mojo, bench/bench_tile_sweep.mojo, kernels/test_mmq.mojo, kernels/test_prefill.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_prefill_q8.md](kernel-facts/amar_matmul_prefill_q8.md): `amar_matmul_prefill_q8`: source `kernels/matmul_prefill.mojo`, registry serve/registry.mojo, kernels/test_prefill.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_regtile.md](kernel-facts/amar_matmul_regtile.md): `amar_matmul_regtile`: source `kernels/matmul.mojo`, registry bench/bench.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_m1.md](kernel-facts/amar_matmul_skinny_m1.md): `amar_matmul_skinny_m1`: source `kernels/matmul_skinny.mojo`, registry bench/bench_coldcache_m1.mojo, bench/bench_coldcache_q8row.mojo, bench/bench_coldcache_row.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_m1_row2.md](kernel-facts/amar_matmul_skinny_m1_row2.md): `amar_matmul_skinny_m1_row2`: source `kernels/matmul_skinny.mojo`, registry serve/registry.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_m1_row.md](kernel-facts/amar_matmul_skinny_m1_row.md): `amar_matmul_skinny_m1_row`: source `kernels/matmul_skinny.mojo`, registry bench/bench_coldcache_q8row.mojo, bench/bench_coldcache_row.mojo, kernels/test_moe_block.mojo, kernels/test_moe_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny.md](kernel-facts/amar_matmul_skinny.md): `amar_matmul_skinny`: source `kernels/matmul_skinny.mojo`, registry bench/bench_coldcache.mojo, bench/bench_decode.mojo, kernels/test_attn_block.mojo, kernels/test_gguf_gemm.mojo, kernels/test_q8_gemm.mojo, kernels/test_ssm_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q2b3row.md](kernel-facts/amar_matmul_skinny_q2b3row.md): `amar_matmul_skinny_q2b3row`: source `kernels/matmul_ternary.mojo`, registry serve/registry.mojo, bench/bench_coldcache_ternary.mojo, kernels/test_ternary_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q4dot.md](kernel-facts/amar_matmul_skinny_q4dot.md): `amar_matmul_skinny_q4dot`: source `kernels/matmul_skinny.mojo`, registry bench/bench_q4dot.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q4rowb.md](kernel-facts/amar_matmul_skinny_q4rowb.md): `amar_matmul_skinny_q4rowb`: source `kernels/matmul_skinny.mojo`, registry serve/registry.mojo, bench/bench_coldcache_mrow.mojo, bench/bench_fixedm_kernel_invariance.mojo, bench/bench_prefill.mojo, bench/bench_prefill_abl.mojo, bench/bench_q4dot.mojo, bench/bench_turbo_rows.mojo, kernels/test_cpu_dot.mojo, kernels/test_cpu_layer.mojo, kernels/test_prefill.mojo, kernels/test_turbo_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q4row.md](kernel-facts/amar_matmul_skinny_q4row.md): `amar_matmul_skinny_q4row`: source `kernels/matmul_skinny.mojo`, registry bench/bench_coldcache_mrow.mojo, kernels/test_mega_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q8b.md](kernel-facts/amar_matmul_skinny_q8b.md): `amar_matmul_skinny_q8b`: source `kernels/matmul_skinny.mojo`, registry bench/bench_coldcache.mojo, kernels/test_q8_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q8dot.md](kernel-facts/amar_matmul_skinny_q8dot.md): `amar_matmul_skinny_q8dot`: source `kernels/matmul_skinny.mojo`, registry serve/registry.mojo, bench/bench_coldcache_mrow.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_q8row.md](kernel-facts/amar_matmul_skinny_q8row.md): `amar_matmul_skinny_q8row`: source `kernels/matmul_skinny.mojo`, registry gemm_q8 dispatch, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_tq1row.md](kernel-facts/amar_matmul_skinny_tq1row.md): `amar_matmul_skinny_tq1row`: source `kernels/matmul_ternary.mojo`, registry serve/registry.mojo, bench/bench_coldcache_ternary.mojo, kernels/test_ternary_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_tq2row.md](kernel-facts/amar_matmul_skinny_tq2row.md): `amar_matmul_skinny_tq2row`: source `kernels/matmul_ternary.mojo`, registry serve/registry.mojo, bench/bench_coldcache_ternary.mojo, kernels/test_ternary_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_skinny_v2.md](kernel-facts/amar_matmul_skinny_v2.md): `amar_matmul_skinny_v2`: source `kernels/matmul_skinny.mojo`, registry bench/bench_coldcache.mojo, bench/bench_coldcache_m1.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_tiled.md](kernel-facts/amar_matmul_tiled.md): `amar_matmul_tiled`: source `kernels/matmul.mojo`, registry bench/bench.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_vec4.md](kernel-facts/amar_matmul_vec4.md): `amar_matmul_vec4`: source `kernels/matmul_vec4.mojo`, registry bench/bench.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_wmma_lds.md](kernel-facts/amar_matmul_wmma_lds.md): `amar_matmul_wmma_lds`: source `kernels/matmul_wmma_lds.mojo`, registry bench/bench_fp16.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_matmul_wmma_pipe.md](kernel-facts/amar_matmul_wmma_pipe.md): `amar_matmul_wmma_pipe`: source `kernels/matmul_wmma_pipe.mojo`, registry serve/spark.mojo, bench/bench_fp16_pipe.mojo, bench/bench_kq_prefill.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_mega_moe_rows.md](kernel-facts/amar_mega_moe_rows.md): `amar_mega_moe_rows`: source `kernels/mega_moe_rows.mojo`, registry mega_moe2_k, no ISA receipt, spills unknown
- [kernel-facts/amar_mega_moe_token.md](kernel-facts/amar_mega_moe_token.md): `amar_mega_moe_token`: source `kernels/mega_moe.mojo`, registry mega_moe_k, no ISA receipt, spills unknown
- [kernel-facts/amar_mega_token.md](kernel-facts/amar_mega_token.md): `amar_mega_token`: source `kernels/mega.mojo`, registry mega_token_k, mega_token_q4_k, mega_token_kq_k, VGPR 256, spills yes
- [kernel-facts/amar_mega_window.md](kernel-facts/amar_mega_window.md): `amar_mega_window`: source `kernels/mega.mojo`, registry mega_win_k, mega_win_q4_k, VGPR 192, spills yes
- [kernel-facts/amar_merge_bf16_planes.md](kernel-facts/amar_merge_bf16_planes.md): `amar_merge_bf16_planes`: source `kernels/state.mojo`, registry kernels/test_moe_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_down.md](kernel-facts/amar_moe_down.md): `amar_moe_down`: source `kernels/moe.mojo`, registry kernels/test_moe_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_down_q4k_dot.md](kernel-facts/amar_moe_down_q4k_dot.md): `amar_moe_down_q4k_dot`: source `kernels/moe.mojo`, registry bench/bench_moe_dot.mojo, kernels/test_moe_block.mojo, kernels/test_moe_rows.mojo, VGPR 156, spills none measured
- [kernel-facts/amar_moe_down_q4k.md](kernel-facts/amar_moe_down_q4k.md): `amar_moe_down_q4k`: source `kernels/moe.mojo`, registry bench/bench_moe_dot.mojo, kernels/test_moe_block.mojo, kernels/test_moe_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_down_q4k_zc.md](kernel-facts/amar_moe_down_q4k_zc.md): `amar_moe_down_q4k_zc`: source `kernels/moe.mojo`, registry kernels/test_moe_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_down_q6k.md](kernel-facts/amar_moe_down_q6k.md): `amar_moe_down_q6k`: source `kernels/moe.mojo`, registry serve/registry.mojo, bench/bench_moe_q6k_rows.mojo, kernels/test_moe_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_gate_up.md](kernel-facts/amar_moe_gate_up.md): `amar_moe_gate_up`: source `kernels/moe.mojo`, registry kernels/test_moe_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_gate_up_q4k.md](kernel-facts/amar_moe_gate_up_q4k.md): `amar_moe_gate_up_q4k`: source `kernels/moe.mojo`, registry kernels/test_moe_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_router_top1.md](kernel-facts/amar_moe_router_top1.md): `amar_moe_router_top1`: source `kernels/moe.mojo`, registry serve/registry.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_router_top8.md](kernel-facts/amar_moe_router_top8.md): `amar_moe_router_top8`: source `kernels/moe.mojo`, registry kernels/test_moe_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_router_top8_sig.md](kernel-facts/amar_moe_router_top8_sig.md): `amar_moe_router_top8_sig`: source `kernels/moe.mojo`, registry serve/registry.mojo, kernels/test_moe_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_moe_sig_gate.md](kernel-facts/amar_moe_sig_gate.md): `amar_moe_sig_gate`: source `kernels/moe.mojo`, registry kernels/test_moe_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_nonfinite_rows.md](kernel-facts/amar_nonfinite_rows.md): `amar_nonfinite_rows`: source `kernels/nanprobe.mojo`, registry serve/registry.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_prefill_swiglu_bf16.md](kernel-facts/amar_prefill_swiglu_bf16.md): `amar_prefill_swiglu_bf16`: source `kernels/matmul_prefill.mojo`, registry swiglu_p, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_argmax_p.md](kernel-facts/amar_q4x_argmax_p.md): `amar_q4x_argmax_p`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_argmax_r.md](kernel-facts/amar_q4x_argmax_r.md): `amar_q4x_argmax_r`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_attn_g.md](kernel-facts/amar_q4x_attn_g.md): `amar_q4x_attn_g`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_attn.md](kernel-facts/amar_q4x_attn.md): `amar_q4x_attn`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_attn_split.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_attn_out.md](kernel-facts/amar_q4x_attn_out.md): `amar_q4x_attn_out`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_attn_split.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_attn_sc.md](kernel-facts/amar_q4x_attn_sc.md): `amar_q4x_attn_sc`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_attn_split.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_attn_sm.md](kernel-facts/amar_q4x_attn_sm.md): `amar_q4x_attn_sm`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_attn_split.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_bcast.md](kernel-facts/amar_q4x_bcast.md): `amar_q4x_bcast`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_delta.md](kernel-facts/amar_q4x_delta.md): `amar_q4x_delta`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_ffn_out.md](kernel-facts/amar_q4x_ffn_out.md): `amar_q4x_ffn_out`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_fmv.md](kernel-facts/amar_q4x_fmv.md): `amar_q4x_fmv`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_gemm.md](kernel-facts/amar_q4x_gemm.md): `amar_q4x_gemm`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, kernels/test_q4x_lanes.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_gnorm_ffn.md](kernel-facts/amar_q4x_gnorm_ffn.md): `amar_q4x_gnorm_ffn`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_gnorm.md](kernel-facts/amar_q4x_gnorm.md): `amar_q4x_gnorm`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_hcdown.md](kernel-facts/amar_q4x_hcdown.md): `amar_q4x_hcdown`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_hcmix.md](kernel-facts/amar_q4x_hcmix.md): `amar_q4x_hcmix`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_hcup.md](kernel-facts/amar_q4x_hcup.md): `amar_q4x_hcup`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_mtp_in.md](kernel-facts/amar_q4x_mtp_in.md): `amar_q4x_mtp_in`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_mtp_tab.md](kernel-facts/amar_q4x_mtp_tab.md): `amar_q4x_mtp_tab`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_ple_conv.md](kernel-facts/amar_q4x_ple_conv.md): `amar_q4x_ple_conv`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_ple_gate.md](kernel-facts/amar_q4x_ple_gate.md): `amar_q4x_ple_gate`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_q3k_row.md](kernel-facts/amar_q4x_q3k_row.md): `amar_q4x_q3k_row`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_lanes.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_q4k_row.md](kernel-facts/amar_q4x_q4k_row.md): `amar_q4x_q4k_row`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_qkprep.md](kernel-facts/amar_q4x_qkprep.md): `amar_q4x_qkprep`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_router.md](kernel-facts/amar_q4x_router.md): `amar_q4x_router`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_ssm_conv.md](kernel-facts/amar_q4x_ssm_conv.md): `amar_q4x_ssm_conv`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_q4x_swiglu.md](kernel-facts/amar_q4x_swiglu.md): `amar_q4x_swiglu`: source `kernels/q4x_kernels.mojo`, registry serve/q4x.mojo, kernels/test_q4x_hostops.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_qgate_split.md](kernel-facts/amar_qgate_split.md): `amar_qgate_split`: source `kernels/attn.mojo`, registry split_k, split_p, VGPR 7, spills none measured
- [kernel-facts/amar_quantize_q8_rows.md](kernel-facts/amar_quantize_q8_rows.md): `amar_quantize_q8_rows`: source `kernels/elementwise.mojo`, registry serve/registry.mojo, bench/bench_coldcache_mrow.mojo, bench/bench_moe_dot.mojo, bench/bench_q4dot.mojo, kernels/test_moe_block.mojo, kernels/test_moe_rows.mojo, kernels/test_quant.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_quant_q8.md](kernel-facts/amar_quant_q8.md): `amar_quant_q8`: source `kernels/matmul_mmq.mojo`, registry bench/bench_prefill_abl.mojo, kernels/test_mmq.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_realign_gather.md](kernel-facts/amar_realign_gather.md): `amar_realign_gather`: source `kernels/realign_kernels.mojo`, registry kernels/test_realign.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_realign_reduce.md](kernel-facts/amar_realign_reduce.md): `amar_realign_reduce`: source `kernels/realign_kernels.mojo`, registry kernels/test_realign.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_residual_add.md](kernel-facts/amar_residual_add.md): `amar_residual_add`: source `kernels/ssm.mojo`, registry kernels/test_attn_block.mojo, kernels/test_ssm_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_rmsnorm_cast2.md](kernel-facts/amar_rmsnorm_cast2.md): `amar_rmsnorm_cast2`: source `kernels/elementwise.mojo`, registry serve/registry.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_rmsnorm_cast2_q8.md](kernel-facts/amar_rmsnorm_cast2_q8.md): `amar_rmsnorm_cast2_q8`: source `kernels/elementwise.mojo`, registry rmsc2q_k, no ISA receipt, spills unknown
- [kernel-facts/amar_rmsnorm_cast2_rows.md](kernel-facts/amar_rmsnorm_cast2_rows.md): `amar_rmsnorm_cast2_rows`: source `kernels/elementwise.mojo`, registry rmsc2_p, no ISA receipt, spills unknown
- [kernel-facts/amar_rmsnorm_cast.md](kernel-facts/amar_rmsnorm_cast.md): `amar_rmsnorm_cast`: source `kernels/elementwise.mojo`, registry rmsc_k, rmsc_h2, rmsc_p, no ISA receipt, spills unknown
- [kernel-facts/amar_rmsnorm.md](kernel-facts/amar_rmsnorm.md): `amar_rmsnorm`: source `kernels/elementwise.mojo`, registry rms_m, rms_h2, VGPR 12, spills none measured
- [kernel-facts/amar_rope_kv_append.md](kernel-facts/amar_rope_kv_append.md): `amar_rope_kv_append`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, kernels/test_rope_qkv.mojo, kernels/test_spark_attn.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_rope_mrope.md](kernel-facts/amar_rope_mrope.md): `amar_rope_mrope`: source `kernels/vision.mojo`, registry rope_q_m, rope_k_m, VGPR 12, spills none measured
- [kernel-facts/amar_rope_plain.md](kernel-facts/amar_rope_plain.md): `amar_rope_plain`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, kernels/test_rope_qkv.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_rope_qkv.md](kernel-facts/amar_rope_qkv.md): `amar_rope_qkv`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, kernels/test_rope_qkv.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_rope_rows.md](kernel-facts/amar_rope_rows.md): `amar_rope_rows`: source `kernels/elementwise.mojo`, registry kernels/test_elementwise.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_rope_yarn.md](kernel-facts/amar_rope_yarn.md): `amar_rope_yarn`: source `kernels/attn.mojo`, registry rope_q, rope_k, rope_qp, rope_kp, VGPR 11, spills none measured
- [kernel-facts/amar_sample_probs_masked.md](kernel-facts/amar_sample_probs_masked.md): `amar_sample_probs_masked`: source `kernels/sample.mojo`, registry kernels/test_sample_mask.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_sample_probs.md](kernel-facts/amar_sample_probs.md): `amar_sample_probs`: source `kernels/sample.mojo`, registry sample_probs_k, sample_probs_1, VGPR 103, spills none measured
- [kernel-facts/amar_sample_row_masked.md](kernel-facts/amar_sample_row_masked.md): `amar_sample_row_masked`: source `kernels/sample.mojo`, registry sample_row_masked_k, no ISA receipt, spills unknown
- [kernel-facts/amar_sample_row.md](kernel-facts/amar_sample_row.md): `amar_sample_row`: source `kernels/sample.mojo`, registry sample_row_k, sample_row_1, VGPR 101, spills none measured
- [kernel-facts/amar_skinny_reduce_add.md](kernel-facts/amar_skinny_reduce_add.md): `amar_skinny_reduce_add`: source `kernels/matmul_skinny.mojo`, registry r_add, no ISA receipt, spills unknown
- [kernel-facts/amar_skinny_reduce.md](kernel-facts/amar_skinny_reduce.md): `amar_skinny_reduce`: source `kernels/matmul_skinny.mojo`, registry r_qf, r_h, r_hi, r_kv, r_head, no ISA receipt, spills unknown
- [kernel-facts/amar_skinny_reduce_swiglu_bf16.md](kernel-facts/amar_skinny_reduce_swiglu_bf16.md): `amar_skinny_reduce_swiglu_bf16`: source `kernels/matmul_skinny.mojo`, registry r_swiglu, no ISA receipt, spills unknown
- [kernel-facts/amar_skinny_reduce_swiglu.md](kernel-facts/amar_skinny_reduce_swiglu.md): `amar_skinny_reduce_swiglu`: source `kernels/matmul_skinny.mojo`, registry kernels/test_q8_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_softmax_rows.md](kernel-facts/amar_softmax_rows.md): `amar_softmax_rows`: source `kernels/elementwise.mojo`, registry kernels/test_elementwise.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_spec_accept.md](kernel-facts/amar_spec_accept.md): `amar_spec_accept`: source `kernels/sample.mojo`, registry spec_accept_k, VGPR 54, spills none measured
- [kernel-facts/amar_split_bf16_planes.md](kernel-facts/amar_split_bf16_planes.md): `amar_split_bf16_planes`: source `kernels/state.mojo`, registry kernels/test_moe_rows.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_conv_chunk.md](kernel-facts/amar_ssm_conv_chunk.md): `amar_ssm_conv_chunk`: source `kernels/ssm.mojo`, registry conv_p, VGPR 20, spills none measured
- [kernel-facts/amar_ssm_conv_l2g.md](kernel-facts/amar_ssm_conv_l2g.md): `amar_ssm_conv_l2g`: source `kernels/ssm.mojo`, registry convl2g_k, VGPR 66, spills none measured
- [kernel-facts/amar_ssm_conv.md](kernel-facts/amar_ssm_conv.md): `amar_ssm_conv`: source `kernels/ssm.mojo`, registry conv_k, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_delta_chunk.md](kernel-facts/amar_ssm_delta_chunk.md): `amar_ssm_delta_chunk`: source `kernels/ssm.mojo`, registry delta_p, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_delta_chunk_w.md](kernel-facts/amar_ssm_delta_chunk_w.md): `amar_ssm_delta_chunk_w`: source `kernels/ssm.mojo`, registry deltaw_p, VGPR 156, spills none measured
- [kernel-facts/amar_ssm_delta_rows.md](kernel-facts/amar_ssm_delta_rows.md): `amar_ssm_delta_rows`: source `kernels/ssm.mojo`, registry deltar_p, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_delta_step.md](kernel-facts/amar_ssm_delta_step.md): `amar_ssm_delta_step`: source `kernels/ssm.mojo`, registry serve/registry.mojo, bench/bench_launch_floor.mojo, kernels/test_mega_block.mojo, kernels/test_prefill.mojo, kernels/test_ssm_block.mojo, kernels/test_ssm_rows.mojo, VGPR 256, spills yes
- [kernel-facts/amar_ssm_gated_out_bf16.md](kernel-facts/amar_ssm_gated_out_bf16.md): `amar_ssm_gated_out_bf16`: source `kernels/ssm.mojo`, registry gated_k, VGPR 15, spills none measured
- [kernel-facts/amar_ssm_gated_out.md](kernel-facts/amar_ssm_gated_out.md): `amar_ssm_gated_out`: source `kernels/ssm.mojo`, registry kernels/test_ssm_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_gated_out_rows_bf16.md](kernel-facts/amar_ssm_gated_out_rows_bf16.md): `amar_ssm_gated_out_rows_bf16`: source `kernels/ssm.mojo`, registry gated_p, VGPR 12, spills none measured
- [kernel-facts/amar_ssm_gates.md](kernel-facts/amar_ssm_gates.md): `amar_ssm_gates`: source `kernels/ssm.mojo`, registry kernels/test_ssm_block.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_gates_rows.md](kernel-facts/amar_ssm_gates_rows.md): `amar_ssm_gates_rows`: source `kernels/ssm.mojo`, registry gates_p, VGPR 19, spills none measured
- [kernel-facts/amar_ssm_qk_l2norm_gates.md](kernel-facts/amar_ssm_qk_l2norm_gates.md): `amar_ssm_qk_l2norm_gates`: source `kernels/ssm.mojo`, registry l2g_k, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_qk_l2norm.md](kernel-facts/amar_ssm_qk_l2norm.md): `amar_ssm_qk_l2norm`: source `kernels/ssm.mojo`, registry l2_k, no ISA receipt, spills unknown
- [kernel-facts/amar_ssm_qk_l2norm_rows.md](kernel-facts/amar_ssm_qk_l2norm_rows.md): `amar_ssm_qk_l2norm_rows`: source `kernels/ssm.mojo`, registry l2_p, VGPR 9, spills none measured
- [kernel-facts/amar_ssm_reduce_gates.md](kernel-facts/amar_ssm_reduce_gates.md): `amar_ssm_reduce_gates`: source `kernels/ssm.mojo`, registry rgates_k, no ISA receipt, spills unknown
- [kernel-facts/amar_swiglu.md](kernel-facts/amar_swiglu.md): `amar_swiglu`: source `kernels/elementwise.mojo`, registry kernels/test_elementwise.mojo, kernels/test_q8_gemm.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_tok_copy.md](kernel-facts/amar_tok_copy.md): `amar_tok_copy`: source `kernels/elementwise.mojo`, registry tokcp_k, tokcp_b, VGPR 4, spills none measured
- [kernel-facts/amar_tok_remap.md](kernel-facts/amar_tok_remap.md): `amar_tok_remap`: source `kernels/elementwise.mojo`, registry remap_d, VGPR 4, spills none measured
- [kernel-facts/amar_topn_probs.md](kernel-facts/amar_topn_probs.md): `amar_topn_probs`: source `kernels/sample.mojo`, registry topn_probs_k, VGPR 184, spills none measured
- [kernel-facts/amar_trace_sum.md](kernel-facts/amar_trace_sum.md): `amar_trace_sum`: source `kernels/spark_kernels.mojo`, registry serve/spark.mojo, no ISA receipt, spills unknown
- [kernel-facts/amar_turbo_rows.md](kernel-facts/amar_turbo_rows.md): `amar_turbo_rows`: source `kernels/turbo_rows.mojo`, registry bench/bench_turbo_rows.mojo, kernels/test_turbo_rows.mojo, VGPR 147, spills none measured
- [kernel-facts/amar_widen_bf16.md](kernel-facts/amar_widen_bf16.md): `amar_widen_bf16`: source `kernels/ssm.mojo`, registry widen_1, VGPR 5, spills none measured

## archive/: superseded docs

- [archive/ENGINE-ROADMAP.md](archive/ENGINE-ROADMAP.md): Engine roadmap: what llama.cpp has that we don't
- [archive/README.md](archive/README.md): where each archived doc came from and what replaced it
- [archive/lanes/2026-11-21-moe-paging-prereg.agy.md](archive/lanes/2026-11-21-moe-paging-prereg.agy.md): Partner Review: Expert Paging Preregistration on q4x (w0X:p8)
- [archive/lanes/2026-11-21-moe-paging-prereg.md.agy.md](archive/lanes/2026-11-21-moe-paging-prereg.md.agy.md): alias (a relative link) of the agy prereg review above
- [archive/lanes/2026-11-21-moe-paging-prereg.md.codex.md](archive/lanes/2026-11-21-moe-paging-prereg.md.codex.md): MoE paging preregistration review
- [archive/lanes/2026-11-21-moe-paging-report.agy.md](archive/lanes/2026-11-21-moe-paging-report.agy.md): Partner Review: MoE Expert Paging Report on q4x (lane moe-paging)
- [archive/lanes/2026-11-21-moe-paging-report.md.agy.md](archive/lanes/2026-11-21-moe-paging-report.md.agy.md): alias (a relative link) of the agy report review above
- [archive/lanes/2026-11-21-moe-paging-report.md.codex.md](archive/lanes/2026-11-21-moe-paging-report.md.codex.md): MoE paging report review
- [archive/lanes/2026-11-21-sleep-trainer-review.md.codex.md](archive/lanes/2026-11-21-sleep-trainer-review.md.codex.md): Sleep-trainer review
- [archive/lanes/2026-11-21-tool-parity-report.agy.md](archive/lanes/2026-11-21-tool-parity-report.agy.md): Partner Review: Tool Parity Report (lane tool-parity)
- [archive/lanes/2026-11-21-tool-parity-report.md.codex.md](archive/lanes/2026-11-21-tool-parity-report.md.codex.md): Tool-parity report review
- [archive/plans/2026-11-21-metis-sleep-loop.agy.md](archive/plans/2026-11-21-metis-sleep-loop.agy.md): Critique: Metis Sleep Loop and Sleep Prereg (2026-11-21)
- [archive/plans/2026-11-21-metis-sleep-loop.md.codex.md](archive/plans/2026-11-21-metis-sleep-loop.md.codex.md): Metis sleep loop and preregistration review
- [archive/plans/2026-11-21-tool-parity-prereg.agy.md](archive/plans/2026-11-21-tool-parity-prereg.agy.md): Partner Review: Metis Tool Parity Preregistration (2026-11-21)
- [archive/plans/2026-11-21-tool-parity-prereg.md.codex.md](archive/plans/2026-11-21-tool-parity-prereg.md.codex.md): Tool-parity preregistration review
