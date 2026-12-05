#!/usr/bin/env bash
set -euo pipefail

case "${0##*/}" in
    gpu-wait) echo "mock GPU"; exit 0 ;;
    engine)
        if [[ ${BARO_SERVE:-} == 1 ]]; then
            cat >/dev/null
            printf '%s\n' '{"id":1,"error":"prompt token outside the vocabulary"}' \
                '{"id":2,"error":"prompt+n exceeds tmax 2048"}' '{"id":3,"done":true,"n":1,"finish":"length"}'
            exit 0
        fi
        token=${FIXTURE_TOKEN:-1}
        if [[ ${Q4X_SPEC:-} == 3 && ${BAD_IDS:-} == 1 ]]; then token=2; fi
        printf 'ids'
        for ((i = 0; i < 256; i++)); do printf ' %s' "$token"; done
        printf '\n'
        if [[ ${Q4X_SPEC:-} == 3 ]]; then
            printf 'spec rounds 100 gen ms/token %s\n' "${TIMING:-8}"
        fi
        exit 0 ;;
esac

cd "$(dirname "$0")/../.."
fail() { echo "FAIL selftest: $*" >&2; exit 1; }
mkdir -p .work
work=$(mktemp -d .work/q4x-gate-test.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
ln -s "$PWD/bench/tests/q4x-35b-gate-selftest.sh" "$work/gpu-wait"
ln -s "$PWD/bench/tests/q4x-35b-gate-selftest.sh" "$work/engine"
export PATH="$PWD/$work:$PATH" GPU_WAITING_ROOM_JOB=mock
touch "$work/model"
gate=(bench/q4x-35b-check.sh "$work/run" "$work/engine" "$work/model" 0)

"${gate[@]}" 100 > "$work/log"
rg -q '^Speculative decode: 125.00 tok/s$' "$work/run/receipt.txt" || fail "control timing"
cp "$work/run/greedy.ids" "$work/reference.ids"
"${gate[@]}" 100 "$work/reference.ids" > "$work/log"
[[ -s "$work/run/reference.sha256" ]] || fail "missing reference manifest"
if BAD_IDS=1 "${gate[@]}" 100 > "$work/log" 2>&1; then fail "accepted wrong IDs"; fi
[[ ! -e "$work/run/receipt.txt" && ! -e "$work/run/reference.sha256" ]] || fail "stale receipt or reference manifest"
rg -q '^FAIL spec:' "$work/log" || fail "wrong failure for changed IDs"
if "${gate[@]}" 0oops > "$work/log" 2>&1; then fail "accepted invalid floor"; fi
rg -q '^FAIL setup: invalid throughput floor$' "$work/log" || fail "wrong failure for invalid floor"
if TIMING=8oops "${gate[@]}" > "$work/log" 2>&1; then fail "accepted malformed timing"; fi
rg -q '^FAIL throughput:' "$work/log" || fail "wrong failure for malformed timing"
if TIMING=1e-320 "${gate[@]}" > "$work/log" 2>&1; then fail "accepted infinite rate"; fi
rg -q '^FAIL throughput:' "$work/log" || fail "wrong failure for infinite rate"
if "${gate[@]}" 1e999 > "$work/log" 2>&1; then fail "accepted infinite floor"; fi
rg -q '^FAIL setup: invalid throughput floor$' "$work/log" || fail "wrong failure for infinite floor"
if "${gate[@]}" 0 "$work/run/greedy.ids" > "$work/log" 2>&1; then fail "accepted overlapping reference"; fi
rg -q '^FAIL setup: reference IDs overlap' "$work/log" || fail "wrong failure for overlapping reference"
cmp "$work/reference.ids" "$work/run/greedy.ids" || fail "reference changed"
if FIXTURE_TOKEN=248320 "${gate[@]}" > "$work/log" 2>&1; then fail "accepted out-of-vocabulary IDs"; fi
rg -q '^FAIL greedy: expected 256 valid generated IDs$' "$work/log" || fail "wrong failure for invalid IDs"
echo "PASS Q4X gate regressions"
