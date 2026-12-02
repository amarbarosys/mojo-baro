# Connect any MCP server to mojo-baro in one step (2026-12-02)

Ask (Mario, 2026-12-02): "easy connect any mcp-server to mojo-baro". Builds on lane-agent
(`docs/design/agent-lane.md` there): `agentkit::mcp::Client` with stdio and streamable HTTP (+ headers),
servers named in `profiles/agent/*.toml`, `${ENV:}`/`${FILE:}` secrets. Runs right after lane-agent merges.

## Today a user writes TOML by hand; the target is one command, one paste or one form

| # | item | done when (the way a user meets it) | size |
|---|---|---|---|
| C1 | `baro mcp add NAME -- CMD ARGS...`, `baro mcp add NAME --url URL [--header K=V]`, `list`, `remove`, `test` (initialize + tools/list + one ping, prints tool names and the first error line) | add a stdio server and an HTTP server from a shell, `baro mcp test` lists their tools | S |
| C2 | import: `baro mcp import [--from claude-code|claude-desktop|cursor|vscode|codex|FILE]` reads the standard `mcpServers` JSON (and codex TOML), shows the list, adds the picked ones; secrets in env/headers become `${FILE:...}` refs to a 0600 file, never copied into a profile | import from `~/.claude.json` here, the servers answer `baro mcp test` | S |
| C3 | GUI "MCP servers" page: add by command or URL, paste an `mcpServers` JSON block, status dot (connected, tool count, last error), test button, stderr log, per-tool switch (on/off, read or mutate) | page used in the browser: paste a block, server goes green, a chat calls its tool | M |
| C4 | hot reload: add, remove or edit a server without a baro-serve restart; running sessions keep their snapshot | add a server while a chat runs; the next session sees it, the running one is not cut | S |
| C5 | transports: legacy two-channel SSE (crawl4ai `/mcp/sse`, older servers); OAuth 2.1 for remote HTTP servers (MCP auth spec: discovery, PKCE, token refresh, token in the 0600 store) | crawl4ai over SSE lists tools; one OAuth server connects after one browser login | M |
| C6 | safety default: a new server's tools start as "mutate" (every call needs a GUI approval) until the owner marks a tool read-only; text from tools is data, never instructions (lane-agent rule) | a fresh server's call shows in the approval queue | XS |

Out of scope here: mojo-baro as an MCP server (feature item 24, lane-features).

## Rules

Confirm by hand, then script, then run, then read the result; never guess a config format: read each
client's real file on this machine; name the readers before changing state (running sessions, profiles,
the web service worker cache); a dry run that stopped before a step proves nothing about that step.
