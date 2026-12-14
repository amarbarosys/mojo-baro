# Brainnet + Muse fused roadmap (mojo-baro)

## Standard (now)
- Brainnet nervous system = coordination bus: `~/iTools/brain-net/brain-net` (emit/state/claim/release/wait/gc).
- No herdr payload for muse runtime coordination. Agents read one state file (`brain-net state`), claim atomically, emit sense/pain/reward, release with receipt.
- Muse champion loop wired: `muse_loop.sh` emits+claims+releases; `enforce_muse_gate.sh` requires brain-net.
- Codebase-memory MCP first for code navigation; MCP parity required (codebase-memory, coios-hub, amarbaro-devtools, toolscript, code-atlas, agentmodder).
- Default implementation target: Mojo (`~/iTools/brain-net/brain_net.mojo` scaffold). Python shim is v0 oracle.

## Fused model method (A+B)
- One champion harness contract for all models (muse, qwen4, candidate): same gate/cases/sleep/score/brainnet signals.
- Per-model profile only: `*_champion.env` + system prompt + serve wrapper.
- A/B on same cases when GPU free: baseline muse, then candidate; winner default, loser fallback region.
- Lesson transfer: portable rules tagged `source=model transferred-unverified` until verified by receiving model.

## Milestones
1. v0 brain-net shim + test PASS + gate enforcement (done).
2. Live muse serve + 6/6 benchmark baseline (blocked on gpu-wait).
3. Deep SINDEX consolidation on muse; validate transferred qwen4 lessons.
4. Build `sindex_transfer_queue.json` + delta/queue mode in sleep loop.
5. Candidate model profile wired to same harness; A/B receipt.
6. Mojo port of brain-net with parity test; make Mojo binary default.
7. Solo-muse canary (1-file repair) with brain-net receipts only.

## Proof
- brain-net test: `python3 ~/iTools/brain-net/test_brain_net.py` PASS.
- 2-agent simulation: second claim refused, both regions visible in one state read.
- Gate: `enforce_muse_gate.sh` PASS with brain-net required.
