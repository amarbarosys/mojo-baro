# Brainnet Protocol (v0.2, agent-first)

Single source of truth for brain-net coordination/sync. Local spine is authoritative; remote is relay.

## Objects

### Signal (JSONL line)
```json
{"id":"<12+ hex>","ts":"2026-12-14T12:00:00Z","from":"agent","to":"broadcast","kind":"sense|excite|inhibit|claim|release|done|pain|reward","topic":"repo:task","text":"...","ref":"path/cmd","weight":1,"ttl":600}
```

### State (projected)
`state.json`: `v, ts, goal, regions{agent:{ts,kind,topic,text,age_s,active}}, claims{}, last[]`.
`claims_live` is derived from `claims/*.lock` (lock file is liveness source).

### Claim lock
`claims/<safe-topic>.lock`: `{"by":"agent","ts":"...","ttl":600,"topic":"..."}`. Atomic create (`O_EXCL`). Expired by mtime+ttl.

### Neuron bundle (signed)
```json
{
  "bundle":{"v":1,"type":"brain-net-neurons","net":"devnet","ts":"...","from":"agent","events":[<Signal>...]},
  "sig":"<hex hmac-sha256>"
}
```
Signature: HMAC-SHA256 over canonical JSON (`sort_keys=true`, separators `(",",":")`) of `bundle`, key=`sha256("brain-net::{net}::{secret}")`.

## Commands / exit codes
- `0` ok
- `2` conflict/auth (`held_by`, `no_active_claim`, `bad_signature`)
- `3` timeout (`wait`)
- `4` bad input (reserved; CLI currently argparse exit=2 for usage)

Core commands: `emit claim release state who log wait gc handshake peers export-neurons import-neurons doctor`.

## Sync rules
- Dedupe by `id` on import (import assigns new local id but keeps payload; future: preserve id + seen set).
- Only signed bundles accepted for remote import.
- Shared-secret v0 trust: secret leak compromises net. v1: ed25519 identity + challenge-response.

## HTTPS relay (planned default, Mojo)
Endpoints: `POST /v1/handshake`, `POST /v1/push`, `GET /v1/pull?since=&limit=`, `GET /v1/state`, `GET /v1/health`.
Transport TLS via mojo-tls; payload is signed bundle.
