# brain-net

Agent-first nervous system for coordination/sync.

## Commands
- `emit --agent A --kind sense|... --topic T [--text --ref]`
- `claim --agent A --topic T [--ttl]` / `release --agent A --topic T [--ref]`
- `state` / `who` / `log -n 20` / `wait --topic T --kind reward --timeout 30`
- `doctor` (health/readiness JSON)
- `handshake --agent A --net N --secret S` / `peers`
- `export-neurons --agent A --net N --secret S --out f.json` / `import-neurons --net N --secret S --file f.json`
- `serve --net N --secret S [--cert --key]` / `push` / `pull` / `sync [--watch]`
- `propose-neurons` / `review-neuron` / `merge-neuron` / `neuron-status` (GitHub-like review-before-merge)

## Exit codes
- 0 ok
- 2 conflict/auth
- 3 timeout

## Files
- `signals.jsonl` append-only
- `state.json` projection
- `claims/*.lock` atomic liveness
- `peers.json` trusted peer records

v0.2 python shim; Mojo port is default target.
