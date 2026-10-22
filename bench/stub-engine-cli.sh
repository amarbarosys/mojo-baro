#!/usr/bin/env bash
# CPU stand-in for the engine's one-shot CLI mode (BARO_PROMPT), for dry-running bench/decode-arms.sh:
# prints the read-back lines, GENERATED and tok/s_gen. STUB_TOKS sets the rate (default 100.0);
# STUB_DROP="BARO_SPEC" leaves that line out so the read-back must FAIL.
set -euo pipefail
[[ -f ${BARO_PROMPT:?} && -d ${BARO_PACK:?} ]]
[[ ${STUB_DROP:-} == BARO_MEGA ]] || echo "BARO_MEGA: $([[ ${BARO_MEGA:-0} == 1 ]] && echo True || echo False)"
[[ ${STUB_DROP:-} == BARO_SPEC ]] || echo "BARO_SPEC: $([[ ${BARO_SPEC:-0} == 1 ]] && echo True || echo False)"
echo "pack loaded in 1.0 s"
echo "GENERATED: $(head -c 40 "$BARO_PROMPT")"
echo "tok/s_gen: ${STUB_TOKS:-100.0}"
