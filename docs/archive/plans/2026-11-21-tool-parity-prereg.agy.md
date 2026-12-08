# Partner Review: Metis Tool Parity Preregistration (2026-11-21)

Review prepared by `agy-partner` following [partner-workflow.md](file:///home/mario/Brain/protocols/lanes/partner-workflow.md). Rule: short answers, top risks only.
DeepSeek second opinion receipt: [chat_url](https://chat.deepseek.com/a/chat/s/121276d2-87ca-443e-88ff-ccefd644aab7) (tab closed after use).

---

### Top 3 Risks / Failure Modes

1. **Confounded Weight Formats Between Arms:**
   - Arm L runs `llama-server` on F32 `.work/mx/gate/metis-73m-x4096.gguf`, while Arm B runs `tools/baro serve` on `.work/spark-mx/metis-73m-x4096.baro.gguf` ([lines 27-29](file:///home/mario/Projects/mojo/mojo-baro-lanes/tool-parity/docs/plans/2026-11-21-tool-parity-prereg.md#L27-L29)).
   - If `baro.gguf` has quantized tensors (e.g. Q8_0) or differs in weight layout from the oracle GGUF, greedy decoding divergence will reflect precision and numerical rounding rather than host template parity.
2. **First-Turn Render Check Ignores Multi-Turn Tool Chains:**
   - Check 1 ([line 18](file:///home/mario/Projects/mojo/mojo-baro-lanes/tool-parity/docs/plans/2026-11-21-tool-parity-prereg.md#L18)) tests byte parity only on first-turn requests.
   - Tool calling is an iterative multi-turn process where tool responses (`<tool_response>`) and prior assistant calls are appended to the context. If `serve/src/main.rs` formats intermediate turns, delimiters, or escaping differently than Jinja, Check 1 passes while Check 2 fails.
3. **Live Tool Non-Determinism Confounding Engine Parity:**
   - Check 2 runs with real tools ([line 22](file:///home/mario/Projects/mojo/mojo-baro-lanes/tool-parity/docs/plans/2026-11-21-tool-parity-prereg.md#L22)), including clock queries (`now`) and live network requests (`web_search`, `web_fetch`).
   - Clock ticks and live web page changes cause returned tool strings to vary between Arm L and Arm B, forcing divergent subsequent tool calls even when engine decoding is 100% mathematically equivalent.

---

### Single Cheapest Falsifier

**Single-Request Render & Tool Call Differential (<10s CPU/GPU, 1 request):**
Send 1 previously failing toolgate request with `BARO_NEURONS=0` and `neurons: false` to both `tools/baro serve` and `llama-server` using the same GGUF artifact.
- **Falsification check:** Dump the raw rendered prompt bytes, prompt token IDs, and emitted tool-call JSON. If prompt bytes differ, if retrieved notes leak into the prompt, or if the first tool call diverges on a deterministic tool, the fix is falsified immediately before launching all 56 real-tool jobs.

---

### Concrete Improvements

1. **Same-Artifact Factorial Control:** Explicitly verify that `metis-73m-x4096.baro.gguf` has identical tensor weights and precision to `metis-73m-x4096.gguf` before scoring Check 2.
2. **Multi-Turn Fixture in Check 1:** Add a 3-turn test fixture (system, user, assistant call, tool response) to ensure multi-turn conversation formatting is byte-identical.
3. **Deterministic Tool Replay:** Run Check 2 against mocked or cached tool responses for `now` and `web_*` so divergence strictly isolates engine decoding rather than clock/network drift.
4. **Precedence Negative Control:** Add a check verifying that `neurons: false` in the request body overrides `BARO_NEURONS=1` in the server environment.
