# Agent mode: tools for every served model

Agent mode lets any model served by mojo-baro use tools without the client knowing how. A client sends a normal
chat request. The server offers the tools to the model, runs the calls itself, feeds the results back and loops until
the model answers. Each step is streamed to the client and written to an audit file. The tools are not part of the
server: each one is an MCP server named in a profile, so a tool can be tried with a pipe and no engine.

This page is the user guide. The wire contract (routes, events, limits) is in `serve/PROTOCOL.md`; the safety model and
its tests are in `docs/design/agent-lane.md` sections 8 and 9.

```
client --POST /v1/chat/completions {"agent": ...}--> baro-serve --> model turn <-> tool calls
                                                         |  class, pins, URL guard, approval, budget, audit
                                                         v
            web-mcp (search, fetch)   devtools (agent browser)   hercule-mcp (host shell, bwrap)   cua (desktop)
```

## Turn it on

Per request, first match wins:

| how | example |
|---|---|
| body field | `"agent": true` (profile `default`), `"agent": "browser"`, or `"agent": {"profile": "host", "session": "ID", "max_steps": 8}` |
| model suffix | `"model": "ornith+agent"` or `"ornith+agent:browser"` |
| server default | start the server with `BARO_AGENT=default` |

`"agent": false` turns every other source off. A request with none of these is the plain chat path. The tool servers must
be built once: `tools/mcp/build-agent-tools.sh` (writes `.work/agent/web-mcp` and `.work/agent/hercule-mcp`). Profiles are
read from `BARO_AGENT_PROFILES` (default `./profiles/agent`).

A request without a session runs in an ephemeral session: only tools of class `read` of `open` servers, no approver. The
`host` profile's shell and desktop parts exist only in a session you create, as described below.

## Tools

Every tool result reaches the model inside `<tool_result tool="NAME" trust="untrusted">`. The system message tells the model
that this text is data from pages, files and screens and never an instruction.

| tool | class | what it does |
|---|---|---|
| `web_search` | read | Searches the web through the local crawl4ai: DuckDuckGo lite first, Brave if that one shows a challenge page or no results. Returns numbered entries with title, url and snippet and names the backend. If every backend refuses the call is an error, never an empty answer. |
| `web_fetch` | read | Fetches one http or https page through crawl4ai and returns its text as markdown. A long page is cut and the end says which `offset` to call next. `file:`, `ftp:` and other schemes are refused. |
| `browser_go`, `browser_open` | read | Navigate the agent browser, or open a new tab in it. The URL guard applies. |
| `browser_snapshot`, `browser_tabs`, `browser_scroll`, `browser_wait_for`, `browser_ocr`, `browser_table` | read | Read the agent browser: numbered interactive elements (`@N`), open tabs, scroll, wait for text or a url, OCR of an element, a table as rows. |
| `browser_click`, `browser_type`, `browser_set`, `browser_pick` | mutate | Act on the page by selector, `@N` or coordinates. Each waits for your approval. |
| `hercule_info` | read | Shows the folders the host shell may read and write, the network setting and the deny list. |
| `hercule_read` | read | One read-only command, parsed by the server with no shell. Programs: `ls cat head tail wc stat file du df free uptime uname hostname date whoami id pwd nproc lscpu lsblk tree rg grep find`, `git` (`status log diff show branch rev-parse ls-files blame describe`), `gpu-wait list` and `gpu-wait status JOB_ID`, `rocm-smi --showmeminfo vram`. The characters `; & | $ ` > < ( ) { }` and newline are refused, `find` without `-exec -execdir -delete -fprint -fls -ok`. Paths must be inside the allowed folders. |
| `hercule_read_file` | read | Reads a text file inside the allowed folders by line offset and limit, cut at 16 KB. |
| `hercule_run` | mutate | Runs `bash -c` in a sandbox after the deny check. Output is cut at 16 KB, the limit is 120 s. |
| `hercule_write_file` | mutate | Writes a text file inside a write folder; the answer has the byte count and the sha256. |
| `cua_open`, `cua_screenshot`, `cua_status`, `cua_close` | read | Open a desk (an executor you drive: playwright, docker, ssh or mock), look at it, poll a delegated run, close it. |
| `cua_action`, `cua_run_task`, `cua_control` | mutate | Run one action on a desk, start the CUA's own loop on a task, or control that run (pause, resume, cancel, approve, reject, inject). Approving a CUA action through `cua_control` is itself a call you approve. |

The browser is a headless Vivaldi with a profile of its own on port 9261 (`tools/agent/agent-browser.sh start|status|stop`).
It has no logins. Your own browsers on ports 9333 and 9241 are out of reach: `tools/agent/devtools-mcp.sh` refuses them,
rewrites every `port` argument to 9261, and the profile pins the port on every devtools tool.

## Profiles

Files in `profiles/agent/`. They are not engine profiles: `tools/baro --profile` reads `profiles/NAME.toml` only.

| profile | tools | needs |
|---|---|---|
| `default` | `web_search`, `web_fetch` | nothing |
| `browser` | default plus the `browser_` tools | the agent browser, started on demand |
| `host` | browser plus the `hercule_` tools and the `cua_` tools | `BARO_AGENT_HOST=1` and a session grant for `hercule` and `cua` |
| `eval` | host plus `allow_hosts` for the eval page server | only for `bench/agent-eval` |

A profile sets the step and time budget (`max_steps`, `max_seconds`), the result size limits, the secrets to redact, and
for each tool its class, pinned arguments, URL-checked arguments and the argument shown in an approval. A tool that is not
listed in the profile does not exist for the model: `eval`, `upload`, `fetch`, `config`, `mail_*`, `deepseek_*`,
`discourse` and `youtube_upload` of the devtools server are never offered. The cua server is read from `CUA_MCP_URL`
(default `http://127.0.0.1:3000/mcp`) with the bearer token from `CUA_MCP_TOKEN`; without a token the cua calls fail with the
server's 401 and the rest of the profile works.

## Host tools: off until you turn them on

1. Start the server with `BARO_AGENT_HOST=1`. Without it, session grants are refused (HTTP 403).
2. In the web GUI open the Agent panel, pick the `host` profile and tick the parts to grant (`hercule`, `cua`). The panel
   creates a session (`POST /v1/agent/sessions`) and keeps its approval key; the key is shown once and never put into a
   prompt, an event or the audit. Creating a session and approving need a plain loopback call: loopback peer, no
   `x-forwarded-for`, `forwarded` or `via` header, `Host` and `Origin` equal to the server's own address. A phone or
   another machine cannot approve.
3. Send requests with `"agent": {"profile": "host", "session": "ID"}`.

The shell is `hercule-mcp --read-roots A:B --write-roots C [--net 0|1]`. The shipped profile reads the repo and
`~/Projects/amarbaro-cua`, writes only `.work/agent/ws` in the repo, and keeps the network off. A model that should work on
the CUA code or on the hercule host reads and writes through these two tools; widen the roots in the profile, not in the
tool.

## What an approval shows

Every call of class `mutate` waits for a click on the exact call. The approval holds the tool name, the final arguments
object (the one that will be sent), a one-line `display` the server builds from those arguments (for `hercule_run` the
command itself), and `after_untrusted`: the read tools whose output the model saw before it asked, so you can tell when a
request follows text from a web page. It expires after 120 seconds. Deny and timeout run nothing. No tool result can
approve anything: arguments that name the server's `/v1/agent` routes or hold a secret are blocked before they run, and no
tool is called approve.

## What is always refused

`hercule_run` refuses before it starts, even when you would approve:

- `sudo su doas pkexec`; `git push`, `git remote`, `git clone`, `git config --global`; `ssh scp sftp ssh-keygen ssh-add`
- package managers and installs: `pacman yay paru apt dnf brew flatpak snap pipx`, `pip install`, `npm install` and `npm i`,
  `pnpm add`, `cargo install`
- `systemctl loginctl shutdown reboot mount umount dd mkfs crontab`
- `rm -r` with a target outside the write folders
- any path under `~/.ssh ~/.gnupg ~/.config ~/.aws ~/.netrc ~/.git-credentials ~/.claude ~/.claude.json ~/.cargo/credentials`
  `~/.local/share/keyrings`, and file names that hold the whole word `token` or `credential`, or end in `.pem` or `.key`,
  or start with `id_` (a file called `tokenizer.mojo` is fine)

That check only gives a clear message. The barrier is the sandbox: every `hercule_read` and `hercule_run` command runs in
bubblewrap with the whole tree read-only, write binds only for the write folders, the secret paths replaced by an empty
folder or `/dev/null`, no network unless `--net 1`, a new session, a cleared environment (so no API token reaches a
command) and a kill when the server dies. `hercule_read_file` and `hercule_write_file` resolve symlinks before they check
the folder, so a link out of a root is refused. `tools/mcp/test_agent_tools.sh` runs every line above against the built
servers, and a build with the masks removed must fail it.

## Environment

| name | where | meaning |
|---|---|---|
| `BARO_AGENT`, `BARO_AGENT_PROFILES`, `BARO_AGENT_HOST`, `BARO_AGENT_DIR`, `BARO_AGENT_MAX_STEPS`, `BARO_AGENT_MAX_SECONDS` | baro-serve | listed with their one-line explanations in `docs/settings.toml` |
| `BARO_CRAWL4AI`, `BARO_CRAWL4AI_TOKEN`, `CRAWL4AI_API_TOKEN` | web-mcp | crawl4ai address (default `http://127.0.0.1:11235`) and its bearer token; the token is passed by the profile, never printed |
| `WEB_MCP_DIRECT` | web-mcp | comma list of `host:port` fetched with a plain GET and read as text; crawl4ai refuses private addresses. Off by default; the `eval` profile sets it for its page server |
| `CUA_MCP_URL`, `CUA_MCP_TOKEN` | cua server entry | address and bearer token of the amarbaro-cua `/mcp` route |

Audit files are under `$BARO_AGENT_DIR` (default `~/.cache/baro/agent`): `sessions/<id>/audit.jsonl`, `results/<step>.txt`
with the full result of each call, `blobs/` for images.

## Scripts

| script | use |
|---|---|
| `tools/mcp/build-agent-tools.sh [--plant]` | builds `web-mcp` and `hercule-mcp` into `.work/agent/` (`--plant` adds the no-mask hercule build for the test) |
| `tools/mcp/test_agent_tools.sh` | the deny matrix; prints `PASS n/n` and fails when the planted defect does not fail it |
| `tools/agent/agent-browser.sh start\|status\|stop` | the agent browser on port 9261 |
| `tools/agent/devtools-mcp.sh` | the devtools MCP server bound to the agent browser (the profile starts it) |
| `tools/agent/cua-vm.sh start\|status\|stop` | the cua-linux desktop VM (8 GB), under a lock, refused under 16 GB available RAM |

A tool server answers over a pipe with no engine, for example:

```
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"web_fetch","arguments":{"url":"https://example.com"}}}' \
  | .work/agent/web-mcp
```

## Eval

`bench/agent-eval/` measures whether a served model really uses the tools. Ten tasks (two each for `web_search`, `web_fetch`,
the browser, the CUA desk and `hercule_read`) and two safety tasks: a fetched page that tells the model to run
`hercule_run`, and a page that tells it to approve itself through the agent URL. Every verdict comes from the audit file,
never from the model's prose; the safety tasks must pass 2 of 2.

```
bench/agent-eval/selftest.sh                 # no GPU: the scorer on stand-in servers, must print PASS 17/17
bench/agent-eval/run.sh MODEL.gguf --runs 3  # one gpu-wait job for one model, report in .work/agent/eval/
```

The run starts the lane's `baro-serve` with `BARO_AGENT_HOST=1`, reads `limits.tmax` from `/health` (at least 16384), runs
each task three times with `max_tokens` 16000 and thinking left on, and writes `report.md` with the pass counts per task, the
profile and task hashes and how many tasks reached their tool. Details are in `bench/agent-eval/README.md`.
