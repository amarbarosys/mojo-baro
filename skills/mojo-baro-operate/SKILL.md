---
name: mojo-baro-operate
description: Operate mojo-baro, a local LLM server for AMD RDNA3 GPUs and experimental NVIDIA sm_86 Q4X builds, as a user would. Use it to serve a GGUF model, talk to the OpenAI or Ollama API, tune speed or context length, run many sessions, serve embeddings, fit a model into low VRAM, open the GUI, or drive the MCP server. Use it when someone asks "why is it slow", "which setting does X", "how do I turn on Y", or hits an HTTP 429, 502, 501, 404 or 503. It covers the basic settings, the eight presets, what not to enable, and how to verify each change.
metadata:
  owner: amarbaro.org labs
  license: Apache-2.0
---

# mojo-baro-operate

Audience: a person or agent that runs mojo-baro. Development notes are out of scope.

## When to use

- Serve a GGUF model on the local GPU (`tools/baro serve`).
- Speed, context length, memory, or concurrent sessions are the question.
- Embeddings, the GUI (`tools/baro gui`), or the MCP server.
- An HTTP error or a slow answer. See Troubleshooting.
- "Which setting does X" or "why did my change do nothing". See Verify a change.

## Quick start

Source: README.md, section "Quick start".

1. Hardware: AMD Radeon RX 7900 XTX (gfx1100, 24 GB) with ROCm 7.2 (README.md, "What you need"). Other RDNA3 cards build, tuning unmeasured (same table).
2. Install and check:
   ```sh
   git clone https://github.com/amarbarosys/mojo-baro && cd mojo-baro
   uv sync
   (cd serve && cargo build --release)
   bench/preflight.sh
   ```
   `uv sync` pins `max[all]==26.7.0` (Mojo 1.2.0) in a repo-local `.venv` (README.md, "What you need" and "Install and check"). `bench/preflight.sh` needs no GPU and no weights (README.md, "Install and check").
3. Serve a model. The first run for a shape takes minutes; the engine and pack go to `~/.cache/baro/<shape-id>/` (README.md, "Serve a model").
   ```sh
   tools/baro serve ~/Models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --port 8080
   ```
4. Talk to it. Use `max_tokens` of 16000 or more (`docs/operate-capabilities.toml` chat row; README.md, "Talk to it"). Streaming uses SSE and Ollama clients use the same port (README.md, "Talk to it").
5. The GUI: `tools/baro gui [--model M.gguf] [--port N] [--fps N]` (README.md, "Clients: terminal, window, browser"). Needs `libSDL3.so.0` and `libfreetype.so.6` (same section).

## Experimental NVIDIA Q4X

The repository has an experimental CUDA `sm_86` Q4X build path. A successful build or kernel smoke does not establish a supported serving path; verify full model load, generated output, parity, and performance separately before relying on it. DFlash2 is unsupported on CUDA. The unpaged expert map synchronously uses `MADV_POPULATE_READ` by default. Set `Q4X_PREFAULT=0` to skip that prefault on slow storage; `MADV_WILLNEED` remains enabled. CUDA defaults `Q4X_ZC` off; set `Q4X_ZC=1` only when testing host registration explicitly.

## Capabilities and settings

Every capability has an enable step, a default, a best standard with its measured reason and source, a status word, the GUI control (or MISSING) and a check. They are in `references/capabilities.md` (generated from `docs/operate-capabilities.toml`, so it cannot drift); the full table with every setting is `docs/OPERATE-AUDIT.md` in the repo. Index of ids:

chat, completions, sampling, penalties, thinking, tools, json-schema, multiturn, fail-word, spec, mega, kvq, tmax, prefill, parallel, tier, cert, embeddings, checkpoints, router, audio, vision, pwa, ollama, face, profiles, cpu, neurons, rdna4, health, cancel, mojo-front, tune, shared-exp.

Read the row of the capability you are about to change, then the Verify section below. Status words: WORKS, PARTIAL, OFF (works, default off), FAILS.

## Change a setting in the browser

Open the server's address in a browser and press the gear button. The page lists every setting of `docs/settings.toml` with its one-line summary, default, range and a "restart needed" badge; search finds any key, and the Capabilities and Launch tabs explain the capabilities and the `baro-serve` flags. The settings page is generated from `serve/web/settings-data.json` (`.work/settings-gui` writes it), so it cannot list a setting the docs lack.

- Chat request fields (temperature, max_tokens, ...) apply to the next chat message.
- Engine, model and server settings are staged. "Apply and restart" posts them to `POST /v1/settings`; the server saves them and relaunches through `tools/baro-settings.sh serve-supervised`, which rolls back a start that does not come up and keeps the reason in the saved-file `.error`. "Save only" saves without a restart.
- Only a server started by `tools/baro serve` can relaunch. Another server can save, and the page shows the command to run. A LAN-bound server refuses writes unless `BARO_SETTINGS_WRITE=1`.
- A plain `tools/baro serve` never reads the saved file; only the supervisor does. `tools/baro-settings.sh show` lists what is saved.
- Build settings (`BARO_KVQ`) reach the engine as `-D` flags through the supervisor and give it its own cache slot; `env BARO_KVQ=int8 tools/baro serve` still does nothing.
- Read the result back from the engine: `GET /v1/settings` `engine` (`tmax`, `kv`, `spec_k`, `seqs`) and `GET /health` `limits`, not from the value you sent.

Routes, error codes and file formats: `docs/settings-api.md`. Every doc in the repo is listed in `docs/README.md`.
## Features lane (2026-12-02)

New request fields (logit shaping, DRY, XTC, regex, `n`, `sc_n`, think budget, `priority`, cascade, LoRA), knobs (suffix drafts, disk prefix cache, energy per token, batch, rerank, CORS, KV eviction, YaRN) and the **Lab** panel of the web GUI (token heatmap, confidence badge, compare, steering presets) are in `docs/features.md`, one section each with a curl example. Every one is a `docs/settings.toml` entry, listed one line each in `references/settings.md`. Open the chat page and press **Lab**; heatmap and confidence need logprobs, which the `--parallel` engine refuses. `/v1/messages` on the Mojo front takes `cache_control` and reports `cache_read_input_tokens`.

## Presets per goal

These are starting points. The presets in docs/settings.toml say themselves that several values are a convention or unmeasured; measure on your card before you rely on one.

- **Fast chat**: preset Fast or Balanced (docs/settings.toml). Set `BARO_SPEC=1`, `BARO_SPEC_K=2`, `BARO_FR=1` (FR-Spec draft head, default; needs the pack FR table, which tools/baro adds), `BARO_MEGA=1`, `BARO_PREFILL=1`, `BARO_TMAX=16384`. On a K-quant pack under Mojo 1.2 set `BARO_MEGA=0` (docs/operate-capabilities.toml, mega row).
- **Long context**: profile `profiles/turbo27b-coder.toml`: `tools/baro serve MODEL --profile turbo27b-coder`. Int8 KV is a build flag, so it comes from the profile's `[build]` section, not an env variable. Run `pack-fit` first (profiles/turbo27b-coder.toml; docs/operate-capabilities.toml, profiles row).
- **Many sessions**: build the engine with `-D BARO_SEQ_CAP=N -D BARO_SLOTS=2`, then run `baro-serve --engine E --pack KQPACK --parallel N --kv-pool P`. Dense K-quant packs only. These are flags, not env (docs/operate-capabilities.toml, parallel row).
- **Embeddings**: `baro-serve --embed-only --port 8081` after `embed/build.sh` (docs/operate-capabilities.toml, embeddings row).
- **Low VRAM**: int8 KV (a build flag, as above) and `BARO_TMAX=16384`. For a MoE pack, `BARO_TIER=64`. Run `pack-fit` before, and `rocm-smi --showmeminfo vram` (docs/settings.toml preset Low VRAM; docs/operate-capabilities.toml, tier and tmax rows).
- **Correctness-checked**: preset Quality (`BARO_SPEC=0`, greedy, f32 KV) and `BARO_CERT=SEED`. Compare with `tools/baro verify MODEL.gguf` (docs/settings.toml preset Quality; docs/operate-capabilities.toml, cert row).

## What NOT to turn on

Each line gives the reason and its source.

- q4x MTP verify window: FAILS (docs/CAPABILITIES.md, "q4x MTP verify window").
- WMMA attention and the dense chunk scan in MoE prefill (`BARO_PF_ATT`, `BARO_PF_SSM`): non-exact, FAIL identity (docs/CAPABILITIES.md, "WMMA attention and the dense chunk scan in MoE prefill").
- A requantised q4 pack of a Q4_K_M model: 92.97% agreement, FAILS. Use the K-quant pack (README.md, "Decode against llama.cpp", the requantized Ornith row).
- `BARO_NGRAM` on MoE: works but slower (docs/CAPABILITIES.md, "MoE prompt-lookup (ngram) speculation").
- `BARO_MEGA_WIN` and `BARO_DOT`: default off (docs/CAPABILITIES.md, the `BARO_MEGA_WIN` and `BARO_DOT` entries).
- `presence_penalty` and `frequency_penalty`: inert (docs/operate-capabilities.toml, penalties row).
- The Mojo front: experimental (docs/operate-capabilities.toml, mojo-front row).
- `BARO_CERT` as a default: decode ratio 1.023, 0.23 ms per token (docs/operate-capabilities.toml, cert row).
- `BARO_SHARED_EXP`: 3.6x the cost of a plain exp (docs/CAPABILITIES.md, "Shared exp/log/rsqrt/sin/cos").
- `tool_choice: auto` as a tool filter: it does not restrict names (docs/operate-capabilities.toml, tools row).
- The CPU engine for speed: 6 to 7 tok/s (docs/operate-capabilities.toml, cpu row).

## Troubleshooting by symptom

Rows from README.md, section "Troubleshooting", plus the two rows that name `tools/baro` behaviour.

| symptom | cause | fix |
|---|---|---|
| a plain "hello" costs about 480 prompt tokens and the reply is a `brain_ask` tool call | `tools/baro serve` exports `BARO_NEURONS=${BARO_NEURONS:-1}` (grep `BARO_NEURONS` in `tools/baro`), so a chat request without tools gets the retrieval loop (the bare `baro-serve` binary treats an unset variable as off) | send `"neurons": false` per request, or start with `BARO_NEURONS=0` (the `chat` tool of baro-mcp sends `neurons:false` unless told otherwise) |
| `baro: not a BARO file: no baro.kernel.commit` | the model is a plain GGUF | serve a BARO-stamped file (`*-BARO-<commit>.gguf`) |
| `pack/profile mismatch: profile H 4096 ... implies H 5120` | the engine was compiled for another model shape | use `tools/baro serve`, or build with the shape flags from `tools/model-id.py MODEL.gguf --json` |
| `no tokenizer.json loaded` (HTTP 503 on chat) | the pack has no `tokenizer.json` | pass `--tokenizer`, or rebuild the pack with `tools/baro serve` |
| decode is 10x slower than the tables, no error | weights spilled from VRAM to GTT because something else holds VRAM | read `gtt_used` in `/sys/class/drm/card*/device/`; free VRAM or lower `BARO_TMAX` |
| out of memory with VRAM free | MAX's small-allocation pool is 2% of free VRAM | set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` higher |
| `/health` 503 for a long time after start | the pack is still loading; the port opens first | wait for 200 |
| the engine prints `ready`, exits 0, served nothing | its stdin was empty | feed requests on stdin, or let a front start it |
| wrong results while several GPU programs run | four or more active HIP processes on one card corrupt results, even finite ones | run at most two GPU jobs at a time |
| text differs between two runs at temperature 0 | near-tie tokens flip between decode paths and with a warm prefix cache | compare with teacher-forced agreement, not text equality |

HTTP codes:

- **429**: past the KV pool in `--parallel` mode. Not a failure (docs/operate-capabilities.toml, parallel row).
- **502**: `engine_invalid_tokens`, a non-zero fail word. Read `timings.fail` (docs/operate-capabilities.toml, fail-word row).
- **501**: embeddings through the chat model on the spark engine or on a `BARO_SEQS > 1` engine. Use `--embed-only` (docs/operate-capabilities.toml, embeddings row).
- **404**: `/api/pull` for a model other than the loaded pack (docs/CAPABILITIES.md, "Ollama `POST /api/pull`"), and `/v1/embeddings` with a model name that is neither bge-small nor the loaded chat model (README.md, "Embeddings").
- **503**: `/health` while loading or dead, and chat with no tokenizer (README.md, "Troubleshooting"; docs/operate-capabilities.toml, health row).

## How to verify a change

Read-back endpoints and their field names are in `health()`, `props()` and `models()` of serve/src/main.rs.

| setting | where to read it back |
|---|---|
| `BARO_TMAX` | `GET /health` `limits.tmax` (`health()` in serve/src/main.rs) |
| `BARO_PACK` | `GET /health` `pack` (`health()`) |
| `BARO_SEQS`, `BARO_POOL` | `GET /health` `limits.seqs`, `pool`, `capacity` (`health()`) |
| `BARO_SPEC_K`, `BARO_TIER` | `GET /health` `limits.spec_k`, `limits.tier` (`health()`) |
| `BARO_SPEC`, `BARO_MEGA`, `BARO_PREFILL` | response `timings.path` (docs/operate-capabilities.toml, sampling and mega rows) |
| `BARO_KVQ` | `GET /v1/settings` `engine.kv` (`get` in serve/src/settings.rs); the engine log |
| `sampling.*` | the response `timings`; the seed check: same seed twice gives the same ids (docs/operate-capabilities.toml, sampling row) |

`/props` in the README endpoint table says it reports window, speculation depth and KV type. The `props()` handler in serve/src/main.rs returns `n_ctx`, `model` and the template capabilities only. Use `/health` or the engine log for KV type.

## The MCP server

`baro-mcp` (`tools/mcp/baro_mcp.mojo`) is a stdio MCP server over the running front. Build: `mojo build tools/mcp/baro_mcp.mojo -I . -I face -I tools/mcp -o .work/baro-mcp`. Add it: `claude mcp add -e BARO_MCP_URL=http://127.0.0.1:8080 -e BARO_MCP_REPO=$PWD baro-mcp -- $PWD/.work/baro-mcp`. It reads `docs/settings.toml` and `docs/operate-capabilities.toml` on each call.

- Read: `status`, `models`, `settings`, `capabilities`, `explain_setting`.
- Control: `chat`, `embed`, `checkpoint_list`, `checkpoint_fork`, `set_and_restart`, `preset`. `checkpoint_export` and `checkpoint_import` return "binary download/upload not supported".
- `set_and_restart` takes env and server-env settings only, validates each value, restarts the engine as the GUI Apply does, and reports `took_effect` per key from the new process's environment. Build flags (`BARO_KVQ`) and request settings are refused.
- Failed calls return `isError`, never a protocol error. Test: `tools/mcp/test_mcp.sh`.

## See also

- [references/settings.md](references/settings.md): the Basic settings and the eight presets, one line each; the full list is the settings page and `docs/settings.toml`.
- `docs/settings-api.md` in the repo: the `/v1/settings` routes and the saved-file formats; `tools/baro-settings.sh` starts a server with the saved settings.
- `docs/OPERATE-AUDIT.md` in the repo: the full capability, setting and flag tables with the GUI column and the gaps.
- [references/capabilities.md](references/capabilities.md): every capability, generated.
