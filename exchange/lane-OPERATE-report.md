# lane-operate report

Branch `lane-operate`: operator audit, operator skill, baro-mcp. No kernel, engine or serve source is changed; the diff is docs, `skills/mojo-baro-operate/`, `tools/` (audit generator and gate, `tools/mcp/`, settings-check group) and `face/settings_test.mojo` (counts the `[[setting]]` tables instead of a fixed 182).

## Receipts
- bench/preflight.sh PASS d091af28181e (CPU preflight: ci-checks, rdna4-probe, 38 builds including every run-tests.sh test binary, baro-serve build and unit tests).
- tools/ci-checks.sh passed (lane-merge ran it in the lane worktree).
- run-tests.sh itself was not run: the lane changes no kernel or serve code, so the preflight build of its test binaries is the receipt, not a test run.
- tools/operate-audit-check.sh PASS (six planted defects each fail).
- tools/settings-check (Mojo) PASS: 189 settings, 179 read by the code, README table current; tools/settings-check.py PASS: 177 settings.
- face/settings_gate.sh PASS: settings_test + presets_test + 7 headless frames (Apply plan OCR).
- tools/mcp/test_mcp.sh PASS (protocol against fake servers, planted defects, cold start, dead engine).
- tools/mcp/real_engine_check.sh PASS under `gpu-wait run --timeout 420`: Llama-3.2-1B-Instruct-Q4_K_M BARO file, set_and_restart BARO_TMAX=16384, status limits.tmax 16384, chat "Hello." 42 prompt tokens.
- A real Claude Code client (`claude -p --mcp-config`) listed 13 baro-mcp tools and called explain_setting.

## Decisions taken
- BARO_NEURONS stays on in `tools/baro serve` and `run`; `docs/settings.toml` and `docs/settings-template.toml` now say so (the bare baro-serve binary treats an unset variable as off).
- BARO_MCP_URL and BARO_MCP_REPO are documented (group `tools`, not shown in the face).

## Open
- BARO_KVQ is a build flag but the face Apply path stages it as an env var; static read of `tools/baro:153-181`, not run.
- 34 names read by code (router, whisper, tts, vision, cpu, bake) are not in `docs/settings.toml`; listed in `docs/OPERATE-AUDIT.md`.
- `docs/CAPABILITIES.md:771` (HIP IPC KILLED) contradicts `:38` (PARTIAL via the shim).
