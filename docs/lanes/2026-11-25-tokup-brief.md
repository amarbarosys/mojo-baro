# Lane tokup: mojo-baro tokenizer upgrade (speed, coverage, gate, one tokenizer)

Worktree `~/Projects/mojo/mojo-baro-lanes/tokup`, branch `lane-tokup` (from main cf1af3e). CPU only: no GPU jobs are needed; if one is, `gpu-wait run --timeout S` (lane verify8-r2 holds the GPU).

## Today

- `serve/tokenizer.mojo` (638 lines): reads the GGUF; gpt2 BPE, llama SPM, gemma4; pre-tokenizer regexes per `tokenizer.ggml.pre` via `uregex/`. Engine side.
- HTTP front: Rust `serve/src/text.rs` uses HF `tokenizers` on the pack's tokenizer.json (default `baro-serve`); Mojo front `serve/front/text.mojo` (round 1, text equal to Rust on 3297 rows).
- Tools: tools/baro-tokenize.mojo, gguf-tokenizer-json.mojo, check-tokens.sh, pretok-check.py (oracle), bench/gemma4-tok-parity.sh.
- Not in scope: the Metis BPE tokenizer work (docs/lanes/2026-11-20-tokv3-*, 2026-11-24-tok4-*): private, do not touch or cite.

## Four goals, in this order

1. **Correctness gate first** (`bench/tok-gate.sh`): fixed corpus (code, multilingual incl. Romanian/CJK/Arabic, emoji/ZWJ, whitespace runs, digits, special-token strings, invalid UTF-8 for decode, 16K-token docs). For every pack/model on disk (`~/Models`, `~/.cache/baro/*/packs`): ids equal to llama.cpp `llama-tokenize` and to HF `tokenizers`; decode round-trip byte-equal. Mutant arm (e.g. drop one merge, wrong pre regex) must FAIL. Python only as oracle.
2. **Coverage**: every model on disk loads and passes the gate; add missing `tokenizer.ggml.pre` values and models (WordPiece for bge embed, Unigram/SPM variants) only where a real file needs them. List what is NOT EXERCISED.
3. **Speed**: measure encode/decode tok/s and first-token latency on a 16K prompt (corewait record, heaptide for memory) before any change; then optimise (BPE merge loop with a priority queue or cached word splits, byte-level maps as flat arrays, fewer String allocations, regex pre-split cost). Numbers before/after in each commit; ids byte-equal on the gate.
4. **One tokenizer**: the Mojo front uses `serve/tokenizer.mojo` (same code as the engine); the Rust front's HF dependency becomes oracle only, not the default path. Gate on the front's text tests (serve/front/test_text.mojo) and the 3297-row text oracle. Switching the default server is a design call: write the plan + evidence, ask Mario before flipping `baro-serve`.

## Rules

- Skills before code: mojo-dev, mojo-baro, bench-gates, memory-optimization, corewait, heaptide. `code-reuse find` before new helpers; uregex is vendored (sync by hand, ci-checks drift).
- Builds touching serve/tokenizer.mojo need `-I .`. `bench/preflight.sh --check` before any merge request.
- New tools in Mojo, never new .py under tools/ except oracles. Commit as work lands, pathspec only, no self-tag lines. Mistakes -> docs/rules.md + SINDEX.
- Brain dated note in ~/Brain/mojo/mojo-baro/, whiteboard card (lane-prep opened it) ticked.

## Deliverable

`docs/lanes/2026-11-25-tokup-report.md`: gate table per model, coverage list, speed before/after (corewait), front switch plan, verdict per goal (LANDED / UNVERIFIED + what is missing). Receipts under exchange/receipts/tokup/. Report back: `herd tell w12G:p1 "DONE tokup -> docs/lanes/2026-11-25-tokup-report.md"` (or BLOCK with a path).

## Addendum (Mario, 2026-11-25): skills, SINDEX, tools

- Keep the skills this lane uses current: a wrong or missing step in a skill (mojo-baro, gpu-kernels, bench-gates, mojo-dev, wavewait, corewait, heaptide, ...) is fixed in its SKILL.md under ~/Brain/Skills/ the same turn, then `skilldex`.
- Every lesson or mistake -> `~/Brain/SINDEX/<domain>.md` lesson entry (Write/Edit, all fields) + docs/rules.md line.
- iTools may be fixed or extended at will when the lane needs them: edit under ~/iTools/<cat>/<tool>/, header + tool.toml same commit, `./index-gen --write`; never edit a script a running process executes.
- List the skill, SINDEX and tool changes in the report.
