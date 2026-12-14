# Brain-net + Mojo-Baro: 10 craziest next moves (ranked, feasible)

Source: brain-net state/log + sleep paper (`~/Brain/research/papers/2606.03979-language-models-need-sleep.pdf`, Knowledge Seeding + Dreaming) + mojo-baro latent/muse loops.

## Sleep-paper formulas -> brainnet/mojo-baro mapping

- Knowledge Seeding (upward distill): transfer high-freq working lessons to low-freq stable memory. Map: `muse_lessons.md` (fast) -> `muse_lessons.best.md` / SINDEX / Brain notes (slow) only after verified pass.
- On-policy KS objective: `LKS = E[(1-a) * r(y) - a * D(student||teacher)(y)]`. Map: `a` = trust weight between self-generated lesson reward and teacher/reference agreement. For muse loop: reward = case pass delta; divergence proxy = mismatch vs known-good answer/check token.
- Imitation reward (Eq.3/4): `r = gamma*r_sem + (1-gamma)*r_abs`; `r_abs = 1 - z(y_hat,y)/max(|y_hat|,|y|)` when distance <= z0 else 0. Map: exact token/check pass = r_abs; semantic/behavior pass = r_sem. Use for lesson promotion and replay selection.
- Dreaming: generate synthetic self-tasks from recent failures/context, filter by gradient/importance, keep diverse subset. Map: failure class -> synthetic cases added to `cases_muse_sleep.jsonl`/`cases_muse.jsonl` with dedup + quarantine.
- Synaptic pruning: reset redundant low-rank/fast params after consolidation. Map: prune stale claims/signals/proposals; compress lessons to best snapshot; drop unverified transferred rules that fail N runs.

## 10 craziest (doable)

1. **Blockchain neuron ledger (DONE partial)**: every merged proposal gets hash-chained record (`chain.jsonl`, `prev/hash`). Verify before trust. Next: `brain-net chain-verify`.
2. **Review-before-merge over HTTPS (DONE)**: propose/review/merge endpoints on oracle + Mojo TLS relay. Next: add to Mojo client.
3. **Sleep-driven case dreaming**: on failure, auto-generate 3 variant cases (same failure class, different surface) and quarantine until pass. Uses dreaming filter by reward.
4. **Lesson distillation (KS)**: promote lesson only when pass-rate improves over N rounds; otherwise keep in fast memory. Implements upward distillation.
5. **Replay guard + idempotent merge (DONE)**: sig replay rejected (409), event id dedup, merge idempotent.
6. **Latent handoff bus**: store latent/hidden-state artifact refs in brain-net signals (`ref=latent_manifest.json`) so agents share state by reference, not prompt text.
7. **Two-speed memory**: fast=`signals.jsonl`/claims; slow=`merged proposals`/best lessons/SINDEX. Prune fast, keep slow verified.
8. **Agent parity matrix gate**: CI/gate checks same brain-net MCP present in omp/codex/opencode/gemini/hermes/claude/qwen configs.
9. **Trust scores**: per-agent score from reward/pain/merged/rejected history; quorum can weight trusted reviewers.
10. **Dream arena**: nightly/idle loop replays failed tasks, generates dreams, proposes neuron deltas, requires review+merge before main.

## Implement now (no GPU)
- hash-chain merge proof (done in oracle)
- parity gate script
- chain verify command
- dream-case generator stub (from failures -> JSONL candidates)
- docs + roadmap updates

## GPU-blocked
- live Muse Step 5 6/6 deep consolidation receipt
- latent handoff experiments on running serve
- KS distillation benchmark A/B
