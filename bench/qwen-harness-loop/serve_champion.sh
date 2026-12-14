#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Canonical champion qwen4 serve settings (required). Do not hand-roll flags.
source bench/qwen-harness-loop/qwen4_champion.env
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
# Mode-split defaults: longctx => PREFILL=1 CHUNK=8192 SPEC=0 TMAX=262144; shortctx => PREFILL=0 SPEC=2 CHUNK=0 TMAX=16384
if [ "$MODE" = "longctx" ]; then unset Q4X_TMAX Q4X_PREFILL Q4X_CHUNK Q4X_SPEC Q4X_SPEC_P Q4X_NOSYNC; fi
if [ "$MODE" = "longctx" ]; then
  export Q4X_TMAX="${Q4X_TMAX:-262144}"
  export Q4X_PREFILL="${Q4X_PREFILL:-1}"
  export Q4X_CHUNK="${Q4X_CHUNK:-8192}"
  export Q4X_SPEC="${Q4X_SPEC:-0}"
fi
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-$PWD/bench/qwen-harness-loop/chat-template.jinja}"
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
[ -x "$ENGINE" ] || { echo "FAIL: ENGINE binary missing or not executable: $ENGINE" >&2; exit 2; }
[ -r "$CHAT_TEMPLATE_FILE" ] || { echo "FAIL: chat template missing: $CHAT_TEMPLATE_FILE" >&2; exit 2; }
mkdir -p .work
VISION_EMBED="${BARO_MTMD_EMBED:-$PWD/.work/vision/mtmd-embed}"
VISION_MMPROJ="${BARO_MMPROJ:-/home/mario/Models/Qwen4-35B-A3B-BARO/mmproj-Qwen4-35B-A3B-F16.gguf}"
VISION_TEXT_GGUF="${BARO_TEXT_GGUF:-$BARO_PACK}"
VISION_ON=off
if [ -x "$VISION_EMBED" ] && [ -r "$VISION_MMPROJ" ] && [ -r "$VISION_TEXT_GGUF" ]; then VISION_ON=on; fi
ENGINE_SHA256="$(sha256sum "$ENGINE" | awk '{print $1}')"
GIT_REV="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "champion serve: pack=$BARO_PACK tmax=$Q4X_TMAX prefill=$Q4X_PREFILL chunk=$Q4X_CHUNK spec=$Q4X_SPEC spec_p=$Q4X_SPEC_P mega=$Q4X_MEGA kv_quant=$Q4X_KV_QUANT loop_dir=$Q4X_LOOP_DIR loop_mix=$Q4X_LOOP_MIX loop_depth=$Q4X_LOOP_DEPTH nosync=${Q4X_NOSYNC:-0} mem_cache=${Q4X_MEM_CACHE:-1} disk_cache=${BARO_DISK_CACHE:-0} neurons=${BARO_NEURONS:-0} mtp=${Q4X_MTP:-} warm=$Q4X_WARM warm_pct=$Q4X_WARM_PCT devarg=$Q4X_DEVARG ple_prefetch=$Q4X_PLE_PREFETCH port=$PORT engine=$ENGINE engine_sha256=$ENGINE_SHA256 git_rev=$GIT_REV tokenizer=$TOKENIZER chat_template_file=$CHAT_TEMPLATE_FILE vision=$VISION_ON mtmd_embed=$VISION_EMBED mmproj=$VISION_MMPROJ text_gguf=$VISION_TEXT_GGUF" | tee "$LOG"
INNER_ENV="export BARO_PACK='$BARO_PACK' Q4X_TMAX='$Q4X_TMAX' Q4X_PREFILL='$Q4X_PREFILL' Q4X_WARM='$Q4X_WARM' Q4X_WARM_PCT='$Q4X_WARM_PCT' Q4X_DEVARG='$Q4X_DEVARG' Q4X_PLE_PREFETCH='$Q4X_PLE_PREFETCH' Q4X_CHUNK='$Q4X_CHUNK' Q4X_SPEC='$Q4X_SPEC' Q4X_SPEC_P='${Q4X_SPEC_P:-0.7}' Q4X_MEGA='$Q4X_MEGA' Q4X_KV_QUANT='$Q4X_KV_QUANT' Q4X_LOOP_DIR='$Q4X_LOOP_DIR' Q4X_LOOP_MIX='$Q4X_LOOP_MIX' Q4X_LOOP_DEPTH='$Q4X_LOOP_DEPTH' Q4X_LOOP_PASS_BANKS='${Q4X_LOOP_PASS_BANKS:-1}' Q4X_NOSYNC='${Q4X_NOSYNC:-0}' Q4X_MEM_CACHE='${Q4X_MEM_CACHE:-0}' BARO_DISK_CACHE='${BARO_DISK_CACHE:-0}' BARO_NEURONS='${BARO_NEURONS:-0}'"
if [ -n "${Q4X_MTP:-}" ]; then INNER_ENV+=" Q4X_MTP='$Q4X_MTP'"; fi
if [ "$VISION_ON" = on ]; then INNER_ENV+=" BARO_MTMD_EMBED='$VISION_EMBED' BARO_MMPROJ='$VISION_MMPROJ' BARO_TEXT_GGUF='$VISION_TEXT_GGUF'"; fi
if [ -n "${Q4X_LOOP_REQUIRED:-}" ]; then INNER_ENV+=" Q4X_LOOP_REQUIRED='$Q4X_LOOP_REQUIRED'"; fi
if [ -z "${CRAWL4AI_API_TOKEN:-}" ] && command -v docker >/dev/null 2>&1; then
  CRAWL4AI_API_TOKEN="$(docker inspect crawl4ai --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null | sed -n 's/^CRAWL4AI_API_TOKEN=//p' || true)"
fi
if [ -n "${CRAWL4AI_API_TOKEN:-}" ]; then INNER_ENV+=" CRAWL4AI_API_TOKEN='$CRAWL4AI_API_TOKEN'"; fi
if [ -n "${BARO_CRAWL4AI_TOKEN:-}" ]; then INNER_ENV+=" BARO_CRAWL4AI_TOKEN='$BARO_CRAWL4AI_TOKEN'"; fi
INNER_CMD="cd '$PWD' && $INNER_ENV && exec ./serve/target/release/baro-serve --engine '$ENGINE' --pack '$BARO_PACK' --port '$PORT' --host '$HOST' --tokenizer '$TOKENIZER' --chat-template-file '$CHAT_TEMPLATE_FILE'"
if [ -n "${GPU_WAITING_ROOM_JOB:-}" ]; then exec bash -c "$INNER_CMD"; fi
exec gpu-wait run --exclusive --mem 16 --priority "${PRIORITY:-10}" --timeout "${TIMEOUT:-1800}" -- bash -c "$INNER_CMD"
