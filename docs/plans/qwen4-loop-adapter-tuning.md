# Qwen4 Loop Adapter Tuning (Experimental)

Status: experimental, no quality claim until holdout + 256/256 parity gates pass.

## Command
```bash
.work/loop-adapter-train \
  --seed 42 --eps 0.01 \
  --train <pretok_train.jsonl> \
  --holdout <pretok_holdout.jsonl> \
  --adapter-dir /home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter \
  --out-dir .work/loop-spsa-run1 \
  --engine .work/q4x-dev-logp \
  --pack /home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf
```
Requires `Q4X_LOOP_MIX=1 Q4X_LOOP_DEPTH=3 Q4X_DEVARG=0 Q4X_SPEC=0 Q4X_FORCE_LOGP=1` (enforced by `loop-adapter-train` and `serve/q4x.mojo`).

## Pretokenized JSONL Schema
Each line must be a JSON object with:
- `prompt_ids`: non-empty integer array (`int[]`), encoded with `Tokenizer(<gguf_pack>)` (`serve/tokenizer.mojo`).
- `target_ids`: non-empty integer array (`int[]`), `len(prompt_ids) + len(target_ids) <= Q4X_TMAX`.
- Extra fields (`source`, `id`) are ignored.

## Release Criteria (Train vs Holdout)
1. Exact-pair disjointness between `--train` and `--holdout`.
2. Distinct `sha256` for `cand_plus`, `cand_minus`, and `base` (`plus_sha != minus_sha != base_sha`).
3. Exact engine attestation: `q4x: loop adapter loaded <dir>/loop_adapter_mlx.safetensors depth 3`.
4. Non-zero finite signal (`|plus_score - minus_score| >= 1e-6`).
5. `promoted` = train winner copied to `<out_dir>/best` (`best_score > base_score`); `heldout_pass` = `holdout_best_score >= holdout_base_score`. Release eligibility requires `promoted && heldout_pass`, behavior check, and `bench/q4x-35b-check.sh` 256/256 parity gate.

## Verified Receipts (2026-12-09)
- Single-case: `.work/loop-spsa-run1/receipt.json`
- Resident (`--resident`): `.work/loop-spsa-run1-res/receipt.json` (`heldout_pass=true`, candidate safetensors byte-identical to single-case)

## Final Verified Pilot Gates (2026-12-09)
- **Behavior gate (`.work/loop-spsa-run1/behavior-gate`):**
  - Both `depth 3` chat arms: `0/4` (repetition-loop `502`s).
  - Matched `depth 3`, `Q4X_LOOP_MIX=0`: repetition-loop `502`.
  - `depth 1` and `depth 2` (1 case each): `HTTP 200` with empty answer.
- **Candidate 256-ID parity (`.work/loop-spsa-run1-res/parity`):**
  - Repeated greedy: `256/256` match.
  - `prefill` / `spec`: failed at first token.
- **Stock `depth 3` parity control (`.work/loop-spsa-run1-res/parity-stock-depth3`):**
  - Repeated greedy: `256/256` match.
  - `prefill` and `spec`: diverge at token index `0` (same failure class as candidate).
- **Status:** No release candidate promoted.
