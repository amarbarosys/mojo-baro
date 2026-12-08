#!/usr/bin/env bash
# usage: bench/q4x-35b-check.sh OUT ENGINE MODEL WARM [MIN_TOK_S [REFERENCE_IDS]]
# MIN_TOK_S defaults to 0 for parity-only runs. The active GPU profile is recorded.
set -euo pipefail

out=${1:?output directory required}
engine=${2:?35B binary required}
model=${3:?35B GGUF required}
warm=${4:?warm list or 0 required}
minimum=${5:-0}
reference=${6:-}
number='^[+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$'
fail() { echo "FAIL $1: $2" >&2; exit 1; }

[[ -x "$engine" && -r "$model" ]] || fail setup "missing engine or model"
[[ "$warm" == 0 || -r "$warm" ]] || fail setup "missing warm list"
[[ -z "$reference" || -r "$reference" ]] || fail setup "missing reference IDs"
[[ "$minimum" =~ $number ]] &&
    LC_ALL=C awk -v value="$minimum" -v number="$number" 'BEGIN {exit !(sprintf("%.17g", value + 0) ~ number)}' ||
    fail setup "invalid throughput floor"
if [[ -n "$reference" ]]; then
    for artifact in "$out"/{gpu.txt,engine.sha256,reference.sha256,receipt.txt,{protocol,greedy,greedy2,prefill,spec}.log,{greedy,greedy2,prefill,spec}.ids}; do
        [[ ! "$reference" -ef "$artifact" ]] || fail setup "reference IDs overlap a run artifact"
    done
fi
mkdir -p "$out"
if [[ ! ${GPU_WAITING_ROOM_JOB:-} ]]; then
    exec gpu-wait run --exclusive --mem 16 --timeout 150 -- bash "$0" "$out" "$engine" "$model" "$warm" "$minimum" "$reference"
fi

rm -f -- "$out/receipt.txt" "$out/reference.sha256"
gpu-wait gpu > "$out/gpu.txt"
sha256sum "$engine" > "$out/engine.sha256"
if [[ -n "$reference" ]]; then
    reference_hash=$(sha256sum < "$reference")
    printf '%s  %s\n' "${reference_hash%% *}" "$reference" > "$out/reference.sha256"
fi
unset BARO_SERVE BARO_PACK Q4X_STDIN Q4X_PREFILL Q4X_SPEC Q4X_MTP Q4X_FORCE Q4X_UNFUSED
export Q4X_DEVARG="${Q4X_DEVARG:-1}" Q4X_PLE_PREFETCH=1 Q4X_WARM="$warm" Q4X_WARM_PCT="${Q4X_WARM_PCT:-95}"
prompt=(760 6511 314 9338 369)

env BARO_SERVE=1 BARO_PACK="$model" Q4X_TMAX="${Q4X_TMAX:-2048}" "$engine" > "$out/protocol.log" 2>&1 <<'JSON' ||
{"id":1,"prompt":[248320],"n":1}
{"id":2,"prompt":[760],"n":2049}
{"id":3,"prompt":[760,6511,314,9338,369],"n":1}
JSON
    fail protocol "engine exited, see $out/protocol.log"
rg -Fq '{"id":1,"error":"prompt token outside the vocabulary"}' "$out/protocol.log" ||
    fail protocol "out-of-range token was not rejected"
rg -Fq '{"id":2,"error":"prompt+n exceeds tmax 2048"}' "$out/protocol.log" ||
    fail protocol "excess length was not rejected"
rg -Fq '{"id":3,"done":true,"n":1,' "$out/protocol.log" ||
    fail protocol "valid request after errors did not complete"

run() {
    local arm=$1
    shift
    env Q4X_TMAX="${Q4X_TMAX:-2048}" "$@" "$engine" "$model" 256 "${prompt[@]}" > "$out/$arm.log" 2>&1 ||
        fail "$arm" "engine exited, see $out/$arm.log"
    awk '
        /^ids / {
            n++
            if (NF != 257) exit 1
            for (i = 2; i <= NF; i++) {
                if ($i !~ /^[0-9]+$/ || $i + 0 >= 248320) exit 1
            }
            print
        }
        END {if (n != 1) exit 1}
    ' "$out/$arm.log" > "$out/$arm.ids" || fail "$arm" "expected 256 valid generated IDs"
}

run greedy Q4X_SPEC=0
if [[ -n "$reference" ]]; then
    [[ $(sha256sum < "$out/greedy.ids") == "$reference_hash" ]] ||
        fail greedy "reference token mismatch"
fi
run prefill Q4X_PREFILL=1
run spec Q4X_MTP="$model" Q4X_SPEC="${Q4X_BENCH_SPEC:-3}" Q4X_SPEC_P="${Q4X_SPEC_P:-0.7}"
run greedy2 Q4X_SPEC=0
for arm in prefill spec greedy2; do
    cmp -s "$out/greedy.ids" "$out/$arm.ids" || fail "$arm" "greedy token mismatch"
done

LC_ALL=C awk -v minimum="$minimum" -v number="$number" '
    /^spec rounds / {
        count++
        if (NF >= 6 && $(NF - 2) == "gen" && $(NF - 1) == "ms/token" && $NF ~ number && $NF + 0 > 0) {
            rate = 1000 / $NF
        }
    }
    END {
        if (count != 1 || rate <= 0 || sprintf("%.17g", rate) !~ number) {
            print "FAIL throughput: expected one finite positive generation rate"
            exit 1
        }
        printf "PASS parity: prefill and speculative decode match all 256 greedy IDs\n"
        printf "Speculative decode: %.2f tok/s\n", rate
        if (rate <= minimum) {
            printf "FAIL throughput: %.2f tok/s must exceed %.2f tok/s\n", rate, minimum
            exit 1
        }
    }
' "$out/spec.log" | tee "$out/receipt.txt"
