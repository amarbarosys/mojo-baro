# lane-agent report (2026-12-02)

Verdict: READY for merge on CPU preflight + GPU run-tests. Agent behaviour against a live served model: UNVERIFIED in this report
(no live agent-eval run was part of the merge sweep).

## What landed (30 commits, 113 files, +17,865 / -14)

- `agentkit` (Rust crate): frozen API, strict profile loader (`profiles/agent/NAME.toml`, `${ENV:NAME:-default}`), tool policy,
  URL guard, fencing, redaction, MCP client over stdio and streamable HTTP (one reply capped at 64 MB), tool-call wires for
  Qwen XML, Hermes JSON, Llama JSON and two more families, shipped-profile class table test and planted-defect script.
- `serve`: agent mode, a server-side tool loop with sessions, grants and an approval queue; non-streaming tool calls parse
  through agentkit; streamed agent runs send event chunks; agent turns lower `max_tokens` to the window room the engine reports.
- MCP servers: `web-mcp` (web_search, web_fetch; listed private hosts read directly), `hercule-mcp` (bubblewrap host shell),
  browser, devtools and VM wrappers; profiles default, browser, host, eval.
- Web GUI: Agent panel (tool list, session grants, approval queue); `agent-stub` node stand-in for the agent routes.
- Docs: design doc, agent mode in PROTOCOL.md, agent user guide, agent-eval harness and stand-ins; crawl4ai settings rows are env.

## Merge sweep receipts (coordinator)

- Merged `main` into the lane (`2bbe3ff`): fixture pin `95dfb0b` was missing on the lane; `docs/OPERATE-AUDIT.md` conflict,
  then regenerated with `.work/operate-audit` (`24afccb`, `--check` PASS).
- `bench/preflight.sh` (24G scope): `PASS preflight bc07bdd9afb2` (43 builds).
- `run-tests.sh` under gpu-wait with `STATE_ENGINE=<wt>/.work/preflight/engine-dense`: `FAIL: 0 (none)`, RC=0.
- Logs: `.work/merge-sweep/agent.{preflight3,runtests,lanemerge}.log` in the primary checkout (not storage).

## Open

- Live agent-eval against a served model (the harness landed; no run in this sweep).
