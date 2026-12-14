#!/usr/bin/env bash
# Canonical Muse-Glimmer-30B-Esper4 launcher. ONLY entry point (protocol:
# bench/qwen-harness-loop/MUSE-PROTOCOL.md). Sources muse_champion.env (single truth),
# refuses broken/stale settings, prints a read-back champion line before serving.
# Profiles (MUSE_PROFILE): serve (default, llama+DFlash2 67.0 tok/s) |
#   mojo-bench (native plain 31.5) | mojo-dflash-bench (BROKEN arm, needs MUSE_ALLOW_BROKEN_DFLASH=1)
set -euo pipefail
cd "$(dirname "$0")/../.."
source bench/qwen-harness-loop/muse_champion.env

HOST="${HOST:-127.0.0.1}"
PORT="${MUSE_PORT:-8095}"
# TIMEOUT=0 (default): omit gpu-wait --timeout entirely. A serve is a long-lived resident;
# the old 1800 default made every serve self-kill 30 min after start (daemon timeout kill),
# wedging agent panes with ECONNREFUSED loops. Pass TIMEOUT=<seconds> for a bounded bench serve.
TIMEOUT="${TIMEOUT:-0}"
PRIORITY="${PRIORITY:-10}"
LOG="${LOG:-.work/muse-serve.log}"
mkdir -p .work

fail() { echo "FAIL serve_muse: $*" >&2; exit 2; }
[ "${MUSE_TMAX}" -ge 16384 ] 2>/dev/null || fail "MUSE_TMAX=$MUSE_TMAX < 16384 (repo floor: no run under 16K)"
if [ "${MUSE_PROFILE:-serve}" = "mojo-dflash-bench" ] && [ "${MUSE_ALLOW_BROKEN_DFLASH:-0}" != "1" ]; then
  fail "mojo-dflash-bench is the bench-only arm (serve profile runs dflash by default since 2026-12-14 row-tile fix); set MUSE_ALLOW_BROKEN_DFLASH=1 to bench it explicitly"
fi

case "$MUSE_ENGINE" in
  llama)
    [ -x "$MUSE_LLAMA_SERVER" ] || fail "missing llama-server: $MUSE_LLAMA_SERVER"
    [ -r "$MUSE_GGUF" ] || fail "missing GGUF: $MUSE_GGUF"
    [ "${MUSE_DFLASH:-0}" != "1" ] || [ -r "$MUSE_DRAFT" ] || fail "missing DFlash2 draft: $MUSE_DRAFT (MUSE_DFLASH=1 requires it)"
    # -np 1: single slot so the prompt cache survives across agent turns (37K-token omp schema prefix
    # otherwise re-prefills every turn when slots rotate: first-token 1-2 min -> seconds).
    # MUSE_AGENT_SERVE=1: agent-serve config (no draft, q8 KV) so ctx 131072 fits: omp sends ~37K
    # schema tokens/request and single turns with big reads overflow 64K compaction.
    if [ "${MUSE_AGENT_SERVE:-0}" = "1" ]; then
      YARN_ARGS=""
      if [ "$MUSE_TMAX" -gt 131072 ]; then
        YARN_ARGS="--rope-scaling yarn --rope-scale $((MUSE_TMAX / 131072))"
      fi
      if [ "${MUSE_DFLASH:-0}" = "1" ]; then
        [ "$MUSE_TMAX" -le 131072 ] || fail "agent draft serve only fits at ctx<=131072 (got $MUSE_TMAX); use MUSE_DFLASH=0 for xl/max presets"
        AGENT_VRAM=23
        INNER_CMD="exec '$MUSE_LLAMA_SERVER' -m '$MUSE_GGUF' -md '$MUSE_DRAFT' --spec-type draft-dflash --spec-draft-n-max 15 -ngl 99 -ngld 99 -fa on -np 1 -ctk q8_0 -ctv q8_0 -c '$MUSE_TMAX' $YARN_ARGS --jinja --temp '$MUSE_TEMP' --top-p '$MUSE_TOP_P' --top-k '$MUSE_TOP_K' --host '$HOST' --port '$PORT'"
      else
        INNER_CMD="exec '$MUSE_LLAMA_SERVER' -m '$MUSE_GGUF' -ngl 99 -fa on -np 1 -ctk q8_0 -ctv q8_0 -c '$MUSE_TMAX' $YARN_ARGS --jinja --temp '$MUSE_TEMP' --top-p '$MUSE_TOP_P' --top-k '$MUSE_TOP_K' --host '$HOST' --port '$PORT'"
      fi
    else
      INNER_CMD="exec '$MUSE_LLAMA_SERVER' -m '$MUSE_GGUF' -md '$MUSE_DRAFT' --spec-type draft-dflash --spec-draft-n-max 15 -ngl 99 -ngld 99 -fa on -np 1 -c '$MUSE_TMAX' --jinja --temp '$MUSE_TEMP' --top-p '$MUSE_TOP_P' --top-k '$MUSE_TOP_K' --host '$HOST' --port '$PORT'"
    fi
    VRAM="${AGENT_VRAM:-21}"; ENGINE_SHA="$(sha256sum "$MUSE_LLAMA_SERVER" | awk '{print $1}')"
    ;;
  mojo)
    [ -x "$MUSE_ENGINE_BIN" ] || fail "missing mojo engine: $MUSE_ENGINE_BIN (build: ./.venv/bin/mojo build serve/muse_glimmer.mojo -D DFLASH_MUSE -I .work/muse-glimmer-pack -I . -I kernels -o .work/muse-glimmer/engine)"
    # Stale guard applies to the canonical main-tree engine build. Lane-built binaries
    # (e.g. engine-kv8-64k from lane/kv8) carry their own provenance (lane report + sha);
    # comparing them against main-tree sources Muse is editing would false-fail.
    if [ "$(basename "$MUSE_ENGINE_BIN")" = "engine" ]; then
      for src in serve/muse_glimmer.mojo serve/serve_proto.mojo serve/wire.mojo serve/dflash.mojo kernels/mg_ops.mojo kernels/gemv_kq.mojo kernels/sample.mojo kernels/matmul_skinny.mojo kernels/gemma4_ops.mojo kernels/matmul_prefill_kq.mojo kernels/matmul_prefill_lds.mojo kernels/dattn.mojo kernels/spark_kernels.mojo kernels/moe.mojo kernels/bexp.mojo kernels/q4x_kernels.mojo; do
        [ "$MUSE_ENGINE_BIN" -nt "$src" ] || fail "stale engine binary: $src is newer than $MUSE_ENGINE_BIN; rebuild before serving"
      done
    fi
    [ -r "$MUSE_TOKENIZER" ] && [ -r "$MUSE_TEMPLATE" ] || fail "missing tokenizer/template in $MUSE_PACK_DIR"
    if [ "$MUSE_DFLASH" = "1" ]; then
      [ -r "$MUSE_DFLASH_PACK/pack.bin" ] || fail "MUSE_DFLASH=1 but no draft pack at $MUSE_DFLASH_PACK/pack.bin"
    fi
    INNER_CMD="cd '$PWD' && export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT='$MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT' BARO_PACK='$BARO_PACK' MUSE_DFLASH='$MUSE_DFLASH' BARO_DFLASH_PACK='$MUSE_DFLASH_PACK' && exec ./serve/target/release/baro-serve --engine '$MUSE_ENGINE_BIN' --pack '$BARO_PACK' --tokenizer '$MUSE_TOKENIZER' --chat-template-file '$MUSE_TEMPLATE' --host '$HOST' --port '$PORT'"
    VRAM=23; ENGINE_SHA="$(sha256sum "$MUSE_ENGINE_BIN" | awk '{print $1}')"
    ;;
  *) fail "unknown MUSE_ENGINE=$MUSE_ENGINE (want llama|mojo)" ;;
esac

echo "muse serve: profile=${MUSE_PROFILE:-serve} engine=$MUSE_ENGINE tmax=$MUSE_TMAX dflash=$MUSE_DFLASH draft_pack=$MUSE_DFLASH_PACK gguf=$MUSE_GGUF pack=$BARO_PACK port=$PORT engine_sha256=$ENGINE_SHA git_rev=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) sampling=temp${MUSE_TEMP} top_p${MUSE_TOP_P} top_k${MUSE_TOP_K}" | tee "$LOG"

if [ -n "${GPU_WAITING_ROOM_JOB:-}" ]; then
  exec bash -c "$INNER_CMD"
fi
TIMEOUT_ARG=()
[ "$TIMEOUT" != "0" ] && TIMEOUT_ARG=(--timeout "$TIMEOUT")
exec gpu-wait run --exclusive --vram "$VRAM" --priority "$PRIORITY" "${TIMEOUT_ARG[@]}" -- bash -c "$INNER_CMD"
