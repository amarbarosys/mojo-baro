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
  fail "mojo-dflash-bench is the bench-only arm (serve profile now runs dflash by default, 39.5 tok/s measured 2026-12-14); MUSE_ALLOW_BROKEN_DFLASH=1 required to bench it"
fi
if [[ "${MUSE_ENGINE:-llama}" == "mojo" ]]; then
  [[ -x "$MUSE_ENGINE_BIN" ]] || fail "missing mojo engine $MUSE_ENGINE_BIN"
  # Stale guard applies to the canonical main-tree engine build only; lane-built
  # binaries (engine-kv8-64k etc.) carry lane provenance (see serve_muse.sh).
  if [[ "$(basename "$MUSE_ENGINE_BIN")" == "engine" ]]; then
    for src in serve/muse_glimmer.mojo serve/serve_proto.mojo serve/wire.mojo serve/dflash.mojo kernels/mg_ops.mojo kernels/gemv_kq.mojo kernels/sample.mojo kernels/matmul_skinny.mojo kernels/gemma4_ops.mojo kernels/matmul_prefill_kq.mojo kernels/matmul_prefill_lds.mojo kernels/dattn.mojo kernels/spark_kernels.mojo kernels/moe.mojo kernels/bexp.mojo kernels/q4x_kernels.mojo; do
      [[ -f "$src" ]] || fail "stale-guard source missing: $src"
      [[ "$MUSE_ENGINE_BIN" -nt "$src" ]] || fail "stale engine binary vs $src; rebuild first"
    done
  fi
  [[ -r "$MUSE_TOKENIZER" && -r "$MUSE_TEMPLATE" ]] || fail "missing tokenizer/template in $MUSE_PACK_DIR"
  if [[ "$MUSE_DFLASH" == "1" ]]; then
    [[ -r "$MUSE_DFLASH_PACK/pack.bin" ]] || fail "MUSE_DFLASH=1 but no draft pack"
  fi
else
  [[ -x "$MUSE_LLAMA_SERVER" && -r "$MUSE_GGUF" ]] || fail "serve profile needs llama-server + GGUF"
  if [[ "${MUSE_DFLASH:-0}" == "1" ]]; then
    [[ -r "$MUSE_DRAFT" ]] || fail "MUSE_DFLASH=1 but draft missing: $MUSE_DRAFT"
  fi
fi

# Deleted weak loops must stay deleted (one-off ask script with wrong sampling, superseded by protocol).
[[ ! -e .work/muse-glimmer/ask_muse.sh ]] || fail "weak loop .work/muse-glimmer/ask_muse.sh is back; delete it, use serve_muse.sh + muse_loop.sh"

python3 -m py_compile bench/qwen-harness-loop/muse_sleep_loop.py || fail "muse_sleep_loop.py does not compile"
bash -n bench/qwen-harness-loop/serve_muse.sh bench/qwen-harness-loop/muse_loop.sh || fail "shell syntax"

# Brainnet nervous system (standard): awareness/claims, no herdr.
[[ -x "$HOME/iTools/brain-net/brain-net" ]] || fail "missing brain-net ($HOME/iTools/brain-net/brain-net)"

# Agent profiles must be backed by a live serve at the matching ctx: the gate previously
# passed while a 16K serve profile was running, and muse panes overflowed at 37K schema tokens.
case "${MUSE_PROFILE:-serve}" in
  serve|agent|agent-xl|agent-max|agent-1m)
    MUSE_TMAX="$MUSE_TMAX" MUSE_PORT="${MUSE_PORT:-8095}" python3 - <<'PY' || fail "profile requires live muse serve with ctx == MUSE_TMAX=${MUSE_TMAX} on port ${MUSE_PORT:-8095} (start: MUSE_PROFILE=${MUSE_PROFILE} bash bench/qwen-harness-loop/serve_muse.sh)"
import json, os, sys, urllib.request
port = os.environ.get("MUSE_PORT", "8095"); want = int(os.environ["MUSE_TMAX"])
got = None
try:  # llama.cpp shape: /slots n_ctx
    slots = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=5).read())
    got = slots[0].get("n_ctx") if slots else None
except Exception:
    pass
if not got:
    try:  # baro-serve shape: /health limits.tmax
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read())
        got = (h.get("limits") or {}).get("tmax")
    except Exception as e:
        print(f"gate: serve unreachable on {port}: {e}", file=sys.stderr); sys.exit(1)
if got != want:
    print(f"gate: live ctx={got} != MUSE_TMAX={want}", file=sys.stderr); sys.exit(1)
PY
    ;;
esac

echo "PASS enforce_muse_gate: profile=${MUSE_PROFILE:-serve} engine=$MUSE_ENGINE tmax=$MUSE_TMAX dflash=$MUSE_DFLASH port=$MUSE_PORT"
