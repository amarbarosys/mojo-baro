# Lane tok4 (codex, gpt-6.2-astra): Metis tokenizer v4, about 4 h

Deliverable: `docs/lanes/2026-11-24-tok4-report.md` + the winning tokenizer in `.work/tok4/final/` (tokenizer.json,
q.vocab, gate.txt). Commit by pathspec on main (`git commit -- <paths>`), no push. When done write DONE in
`.work/tok4/final/DONE`.

## Goal
A tokenizer for Metis 2 (2x params, coder + CoT + dialogue + tool use) that wins on speed AND quality and keeps parity with
mojo-baro spark serve and the baro.apk (Android, llama.cpp-based): llama.cpp must tokenize exactly as we do (pre-type in
gguf, byte-exact round trip), and the chat template (`metis.jinja`, `<think>`, `<tool_call>`) must render to the same ids.

## Read first
- `docs/plans/2026-11-23-metis-tok4-prereg.md` (stage A null: every X2T / app-row arm within 1% of x4096; code is the
  weakest source at 2.50 bytes per id vs wiki 4.03).
- `docs/lanes/2026-11-20-tokv3-report.md` (V 8192 chosen by cost = tokens x step time; bigger V lost 3-7%).
- Tools: `miniagi/latent/bpeq.mojo` (train, two-stage superbpe, count, encode/decode), `tok4.sh`, `tokv3-sweep.sh`,
  `tokv3-gate.sh`. Corpus with held-out tails: `.work/tok4/c` (+ app source `.work/tok4/ca`). Build bpeq from source
  (`.work/bpeq` is stale; `.work/tokv3/bpeq` is fresh).

## Levers to test (CPU only, scored per held-out source + ids per tool call)
1. Code-weighted sample (code share up, including indentation runs and identifiers) for the coder goal.
2. Data the new Metis will see: add code, CoT and dialogue text to the sample once `.work/metis2/data/` exists (the
   driver session is downloading it; use what is there).
3. V 8192 vs 12288 judged by cost (the 2x model has a larger body, so the embedding share falls: re-measure the step
   cost on the 2x shape if you need it; ask the driver pane, do not run GPU jobs yourself).
4. Whole-word coverage before stage 2 (X2T) on prose; tool names as single ids if the app rows are weighted up.

## Gate (must pass)
`tokv3-gate.sh` on the winner: byte-exact round trip on every held-out tail, llama.cpp parity (llama-tokenize equal ids on
a sample), template render parity. Report: a table of every arm, the pick and why, and what the pick costs.

## Rules
CPU only, no GPU jobs. No closed-model text in any sample. Mojo for any new tool (no new .py under tools/).
Report back: `~/iTools/bin/herd tell <driver pane> "DONE tok4 -> docs/lanes/2026-11-24-tok4-report.md"`.
