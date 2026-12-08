# Qwen Harness Loop (standard)

Standard: **qwen4 does the work under clear instructions**. When wrong, fix is sent instantly and consolidation sleep runs until it gets it right.

## Loop
1. **Work**: qwen gets task + consolidated lessons (sleep memory).
2. **Verify**: deterministic checker (`expect_claim` + required evidence tokens / command result).
3. **Wrong -> instant fix**: failure reason + output becomes a lesson entry.
4. **Consolidation sleep**: lesson appended to `lessons.md`; next round reloads lessons before prompting.
5. **Repeat until right** (or max rounds).

## Run
```bash
python3 bench/qwen-harness-loop/runner.py
```

## Files
- `cases.jsonl` - eval/work cases (prompt + expected claim/evidence)
- `lessons.md` - consolidated sleep memory (wrong->fix)
- `rounds/*.json` - per-case round receipts
- `rounds/summary.json` - pass/fail summary
- `runner.py` - loop runner

## Evidence (2026-12-08)
- qb-offset: pass rounds=5 (started with 502/degenerate + missing evidence; lessons consolidated; final pass)
- tmax-protocol: pass rounds=2 (wrong claim false -> lesson -> pass)
- nosync-quality: pass rounds=1

## Rules
- Qwen does work; verifier decides.
- No silent wrong answer: every wrong produces a lesson.
- Keep lessons short, concrete, evidence-backed.
- GPU/parity claims still need real gates (`bench/q4x-35b-check.sh` 256/256).
- Every wrong step updates sleep memory + Brain note + SINDEX lesson.
- Qwen prompt includes resource map (codebase-memory MCP, coios-hub/brainnet, amarbaro-devtools, iTools/skills) and KV/latent awareness.
- **After every task: update relevant skills** (method + domain skill) with rule/receipt/lesson.
