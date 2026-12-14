#!/usr/bin/env bash
# Preflight gate for every Muse serve/loop run (mirror of enforce_qwen_gate.sh).
# Refuses broken arms, stale binaries and deleted weak loops. Run before any muse work.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
source bench/qwen-harness-loop/muse_champion.env

fail() { echo "FAIL muse gate: $*" >&2; exit 1; }

for f in \
  bench/qwen-harness-loop/muse_champion.env \
  bench/qwen-harness-loop/serve_muse.sh \
  bench/qwen-harness-loop/muse_sleep_loop.py \
  bench/qwen-harness-loop/muse_loop.sh \
  bench/qwen-harness-loop/cases_muse.jsonl \
  bench/qwen-harness-loop/muse_lessons.md \
  bench/qwen-harness-loop/MUSE-PROTOCOL.md \
  bench/muse-glimmer-speed.sh \
  serve/muse_glimmer.mojo kernels/mg_ops.mojo \
  profiles/muse-glimmer-esper4.toml; do
  [[ -f "$f" ]] || fail "missing required file $f"
done

[[ "${MUSE_TMAX}" -ge 16384 ]] || fail "MUSE_TMAX=$MUSE_TMAX < 16384 (no run under 16K)"
if [[ "${MUSE_PROFILE:-serve}" == "mojo-dflash-bench" && "${MUSE_ALLOW_BROKEN_DFLASH:-0}" != "1" ]]; then
  fail "native DFlash2 arm is BROKEN (18.9 tok/s, 6% acceptance, 2026-12-14); MUSE_ALLOW_BROKEN_DFLASH=1 required to bench it"
fi
if [[ "${MUSE_ENGINE:-llama}" == "mojo" ]]; then
  [[ -x "$MUSE_ENGINE_BIN" ]] || fail "missing mojo engine $MUSE_ENGINE_BIN"
  for src in serve/muse_glimmer.mojo kernels/mg_ops.mojo kernels/gemv_kq.mojo serve/dflash.mojo; do
    [[ "$MUSE_ENGINE_BIN" -nt "$src" ]] || fail "stale engine binary vs $src; rebuild first"
  done
  [[ -r "$MUSE_TOKENIZER" && -r "$MUSE_TEMPLATE" ]] || fail "missing tokenizer/template in $MUSE_PACK_DIR"
  if [[ "$MUSE_DFLASH" == "1" ]]; then
    [[ -r "$MUSE_DFLASH_PACK/pack.bin" ]] || fail "MUSE_DFLASH=1 but no draft pack"
  fi
else
  [[ -x "$MUSE_LLAMA_SERVER" && -r "$MUSE_GGUF" && -r "$MUSE_DRAFT" ]] || fail "serve profile needs llama-server + GGUF + DFlash2 draft"
fi

# Deleted weak loops must stay deleted (one-off ask script with wrong sampling, superseded by protocol).
[[ ! -e .work/muse-glimmer/ask_muse.sh ]] || fail "weak loop .work/muse-glimmer/ask_muse.sh is back; delete it, use serve_muse.sh + muse_loop.sh"

python3 -m py_compile bench/qwen-harness-loop/muse_sleep_loop.py || fail "muse_sleep_loop.py does not compile"
bash -n bench/qwen-harness-loop/serve_muse.sh bench/qwen-harness-loop/muse_loop.sh || fail "shell syntax"

echo "PASS enforce_muse_gate: profile=${MUSE_PROFILE:-serve} engine=$MUSE_ENGINE tmax=$MUSE_TMAX dflash=$MUSE_DFLASH port=$MUSE_PORT"
