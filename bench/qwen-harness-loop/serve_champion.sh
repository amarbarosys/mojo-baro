#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Canonical champion qwen4 serve settings (required). Do not hand-roll flags.
# Auto-resolve from prompt/mode when qwen-settings binary exists.
MODE="${QWEN_MODE:-auto}"
PROMPT="${QWEN_PROMPT:-}"
PROMPT_FILE="${QWEN_PROMPT_FILE:-}"
SETTINGS_BIN="${QWEN_SETTINGS_BIN:-$PWD/.work/qwen-settings}"
if [ -x "$SETTINGS_BIN" ] && { [ -n "$PROMPT" ] || [ -n "$PROMPT_FILE" ] || [ "$MODE" != "auto" ]; }; then
  args=(--mode "$MODE" --format env)
  [ -n "$PROMPT" ] && args+=(--prompt "$PROMPT")
  [ -n "$PROMPT_FILE" ] && args+=(--prompt-file "$PROMPT_FILE")
  # No eval of settings output: allowlisted keys + value charset only.
  while IFS='=' read -r _k _v; do
    case "$_k" in Q4X_*|QWEN_MODE|QWEN_URL|QWEN_HEALTH|QWEN_MAX_TOKENS|QWEN_ENABLE_THINKING|QWEN_TEMPERATURE|QWEN_CONTEXT_CMD|BARO_PACK) ;;
    *) echo "FAIL: qwen-settings emitted disallowed key: $_k" >&2; exit 2 ;;
    esac
    case "$_v" in *[!A-Za-z0-9_./:-]*|"") echo "FAIL: qwen-settings emitted bad value for $_k" >&2; exit 2 ;;
    esac
    export "$_k=$_v"
  done < <("$SETTINGS_BIN" "${args[@]}")
  echo "qwen-settings: mode=${QWEN_MODE} tmax=${Q4X_TMAX} max_tokens=${QWEN_MAX_TOKENS}"
fi
CONTEXT_BIN="${QWEN_CONTEXT_BIN:-$PWD/.work/qwen-context}"
CONTEXT_FILE="${QWEN_CONTEXT_FILE:-$PWD/.work/qwen-context.txt}"
if [ -x "$CONTEXT_BIN" ]; then
  ctx_args=(--mode "$MODE" --format text)
  [ -n "$PROMPT" ] && ctx_args+=(--prompt "$PROMPT")
  [ -n "$PROMPT_FILE" ] && ctx_args+=(--prompt-file "$PROMPT_FILE")
  mkdir -p .work
  "$CONTEXT_BIN" "${ctx_args[@]}" > "$CONTEXT_FILE"
  echo "qwen-context: $CONTEXT_FILE"
elif [ -f "$CONTEXT_FILE" ]; then
  echo "qwen-context: $CONTEXT_FILE"
fi
export BARO_PACK="${BARO_PACK:-/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf}"
# Mode-split defaults: longctx => PREFILL=1 CHUNK=8192 SPEC=0 TMAX=262144; shortctx => PREFILL=0 SPEC=2 CHUNK=0 TMAX=16384
if [ "$MODE" = "longctx" ]; then
  export Q4X_TMAX="${Q4X_TMAX:-262144}"
  export Q4X_PREFILL="${Q4X_PREFILL:-1}"
  export Q4X_CHUNK="${Q4X_CHUNK:-8192}"
  export Q4X_SPEC="${Q4X_SPEC:-0}"
elif [ "$MODE" = "shortctx" ]; then
  export Q4X_TMAX="${Q4X_TMAX:-16384}"
  export Q4X_PREFILL="${Q4X_PREFILL:-0}"
  export Q4X_CHUNK="${Q4X_CHUNK:-0}"
  export Q4X_SPEC="${Q4X_SPEC:-2}"
else
  export Q4X_TMAX="${Q4X_TMAX:-16384}"
  export Q4X_PREFILL="${Q4X_PREFILL:-1}"
  export Q4X_CHUNK="${Q4X_CHUNK:-8192}"
  export Q4X_SPEC="${Q4X_SPEC:-0}"
fi
export Q4X_WARM="${Q4X_WARM:-/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm}"
export Q4X_WARM_PCT="${Q4X_WARM_PCT:-100}"
export Q4X_DEVARG="${Q4X_DEVARG:-1}"
export Q4X_PLE_PREFETCH="${Q4X_PLE_PREFETCH:-1}"
# Safety: no prefill+spec; no nosync for quality loops.
if [ "${Q4X_PREFILL:-0}" = "1" ] && [ "${Q4X_SPEC:-0}" != "0" ]; then echo "FAIL: Q4X_PREFILL=1 with Q4X_SPEC>0 forbidden"; exit 2; fi
if [ "${Q4X_NOSYNC:-0}" = "1" ]; then echo "FAIL: Q4X_NOSYNC=1 forbidden for quality/exam/agent runs"; exit 2; fi
PORT="${PORT:-8092}"
HOST="${HOST:-127.0.0.1}"
TOKENIZER="${TOKENIZER:-${Q4X_TOKENIZER:-/home/mario/Models/Qwen3.5-35B-A3B-tokenizer/tokenizer.json}}"
if [ -n "${Q4X_TOKENIZER_SHA256:-}" ]; then
  _tok_sha="$(sha256sum "$TOKENIZER" | cut -d' ' -f1)"
  if [ "$_tok_sha" != "$Q4X_TOKENIZER_SHA256" ]; then echo "FAIL: tokenizer sha256 mismatch: $_tok_sha != $Q4X_TOKENIZER_SHA256 ($TOKENIZER)" >&2; exit 2; fi
fi
ENGINE="${ENGINE:-.work/q4x-dev}"
LOG="${LOG:-.work/qwen-champion-serve.log}"
mkdir -p .work
echo "champion serve: pack=$BARO_PACK tmax=$Q4X_TMAX prefill=$Q4X_PREFILL chunk=$Q4X_CHUNK spec=$Q4X_SPEC warm=$Q4X_WARM warm_pct=$Q4X_WARM_PCT devarg=$Q4X_DEVARG ple_prefetch=$Q4X_PLE_PREFETCH port=$PORT engine=$ENGINE" | tee "$LOG"
exec gpu-wait run --exclusive --mem 16 --priority "${PRIORITY:-10}" --timeout "${TIMEOUT:-1800}" -- bash -c "cd '$PWD' && export BARO_PACK='$BARO_PACK' Q4X_TMAX='$Q4X_TMAX' Q4X_WARM='$Q4X_WARM' Q4X_WARM_PCT='$Q4X_WARM_PCT' Q4X_DEVARG='$Q4X_DEVARG' Q4X_PLE_PREFETCH='$Q4X_PLE_PREFETCH' Q4X_CHUNK='$Q4X_CHUNK' Q4X_SPEC='$Q4X_SPEC' && if [ '${Q4X_PREFILL:-0}' = '1' ]; then export Q4X_PREFILL=1; else unset Q4X_PREFILL; fi && exec ./serve/target/release/baro-serve --engine '$ENGINE' --pack '$BARO_PACK' --port '$PORT' --host '$HOST' --tokenizer '$TOKENIZER'"
