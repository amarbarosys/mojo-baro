#!/usr/bin/env bash
# Shared env for benchmarkhq runs.
export BARO_ROOT="${BARO_ROOT:-/home/mario/Projects/mojo/mojo-baro}"
export BARO_MODEL="${BARO_MODEL:-/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf}"
export BARO_ENGINE="${BARO_ENGINE:-$BARO_ROOT/.work/q4x-35b-dflash}"
export BARO_HOST="${BARO_HOST:-127.0.0.1}"
export BARO_PORT="${BARO_PORT:-8000}"
export BARO_BASE_URL="${BARO_BASE_URL:-http://$BARO_HOST:$BARO_PORT/v1}"
export BARO_API_KEY="${BARO_API_KEY:-local-baro}"
export BARO_TMAX="${BARO_TMAX:-16384}"
export BARO_SPEC="${BARO_SPEC:-3}"
export BARO_WARM="${BARO_WARM:-$BARO_ROOT/.work/q4_40.warm}"
export BARO_WARM_PCT="${BARO_WARM_PCT:-95}"
export Q4X_PREFILL="${Q4X_PREFILL:-1}"
export Q4X_CHUNK="${Q4X_CHUNK:-64}"
export Q4X_DEVARG="${Q4X_DEVARG:-1}"
# Looped-Qwen4 adapter (default on in q4x 35B build; set explicitly for clarity)
export Q4X_LOOP_DIR="${Q4X_LOOP_DIR:-$BARO_ROOT/.work/looped-qwen4-adapter/sushi/default_t3}"
export Q4X_LOOP_MIX="${Q4X_LOOP_MIX:-1}"
