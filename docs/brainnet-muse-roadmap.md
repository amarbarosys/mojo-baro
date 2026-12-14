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
2. v0.2 handshake + signed neuron bundle export/import verified (done).
3. Freeze bundle contract + doctor/JSON exit-code CLI + localhost push/pull parity (doctor+contract+push/pull oracle DONE).
4. Mojo HTTPS relay (`serve/push/pull`) via mojo-tls (default), same contract (VERIFIED: /v1/health+/v1/state+/v1/push+/v1/pull over TLS; HMAC-SHA256 verify+sign; dedup/limit; buffered POST handling; 2-agent sync through Mojo binary PASS with dup skipped and both regions visible).
5. Awareness loop: `brain-net sync --watch` verified (HTTPS, periodic push/pull). Muse loop hooks integrated (pull-before-claim, push-on-reward/pain/release) behind BRAIN_NET_SYNC_* env vars; mock smoke PASS (observer imported muse-loop-smoke sense/claim/reward/release over HTTPS).
6. Live muse serve + 6/6 benchmark baseline (blocked on gpu-wait, no :8095 serve; active job mxn7bvo3b3yl seen earlier).
6. Deep SINDEX consolidation on muse; validate transferred qwen4 lessons.
7. Candidate model profile wired to same harness; A/B receipt.
9. ed25519 identity/challenge + revocation (BLOCKED: needs keygen/sign/verify impl; shared-secret HMAC v0 enforced now).
9. Neuron commit/review/merge flow (VERIFIED): oracle + Mojo TLS relay serve propose/review/merge/proposal over HTTPS. Smoke: propose pending -> merge 409 quorum_not_met -> review approve -> merge 200 merged imported=1 -> proposal merged -> state signals=1. Bad sig blocked.
10. ed25519 identity/challenge + revocation (BLOCKED: needs keygen/sign/verify impl; shared-secret HMAC v0 enforced now).
11. Mojo brain-net binary default (relay+client smoke PASS over HTTPS: /tmp/brain-net-serve + /tmp/brain-net-client, 2-agent push/pull verified; receipt docs/brainnet-mojo-https-receipt.txt). Replay guard (409 replay_bundle on same signed bundle) + state projection on push verified.

Plan: `.work/brainnet-https-plan.md`.

## Proof
- brain-net test: `python3 ~/iTools/brain-net/test_brain_net.py` PASS.
- 2-agent simulation: second claim refused, both regions visible in one state read.
- Gate: `enforce_muse_gate.sh` PASS with brain-net required.
