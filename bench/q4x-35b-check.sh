#!/usr/bin/env bash
# usage: bench/q4x-35b-check.sh OUT ENGINE MODEL WARM [MIN_TOK_S [REFERENCE_IDS]]
# MIN_TOK_S defaults to 0 for parity-only runs. The active GPU profile is recorded.
# REFERENCE_IDS is required; without it the gate FAILs, or with EXPLORE=1 it
# runs capped at UNVERIFIED and exits 3. Q4X_TMAX defaults to 16384 (the 16K floor).
set -euo pipefail

out=${1:?output directory required}
engine=${2:?35B binary required}
model=${3:?35B GGUF required}
warm=${4:?warm list or 0 required}
minimum=${5:-0}
reference=${6:-}
number='^[+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$'
fail() { echo "FAIL $1: $2" >&2; exit 1; }

gate_tmax=${Q4X_TMAX:-16384}
gate_bench_spec=${Q4X_BENCH_SPEC:-3}
gate_spec_p=${Q4X_SPEC_P:-0.7}
explore=${EXPLORE:-}

[[ -x "$engine" && -r "$model" ]] || fail setup "missing engine or model"
[[ "$warm" == 0 || -r "$warm" ]] || fail setup "missing warm list"
if [[ -z "$reference" && -z "$explore" ]]; then
    fail setup "REFERENCE_IDS required (arg 6 absent); set EXPLORE=1 for an UNVERIFIED run"
fi
[[ -z "$reference" || -r "$reference" ]] || fail setup "missing reference IDs"
[[ "$gate_tmax" =~ ^[0-9]+$ ]] || fail setup "invalid Q4X_TMAX=$gate_tmax"
(( gate_tmax >= 16384 )) || fail setup "Q4X_TMAX=$gate_tmax below the 16384 floor"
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
    exec gpu-wait run --exclusive --mem 16 --timeout 1200 -- env Q4X_TMAX="$gate_tmax" Q4X_BENCH_SPEC="$gate_bench_spec" Q4X_SPEC_P="$gate_spec_p" EXPLORE="$explore" bash "$0" "$out" "$engine" "$model" "$warm" "$minimum" "$reference"
fi

# Arm identity: drop every ambient Q4X_*/BARO_* knob, then set the gate's own.
knobs=(Q4X_35B Q4X_ABLATE Q4X_ATTSPLIT Q4X_CHUNK Q4X_COUNT_DISPATCH Q4X_CPUMISS Q4X_DENSE Q4X_DEVARG Q4X_DFLASH Q4X_DFLASH_PACK Q4X_DRAFT_VOCAB Q4X_DUMP Q4X_DUMP_ATT Q4X_DUMP_TAIL Q4X_ECACHE_GB Q4X_ECACHE_MARGIN_MB Q4X_EXPERTS Q4X_F2B Q4X_FORCE Q4X_FORCE_LOGP Q4X_HIDDEN Q4X_HIDDEN_F32 Q4X_HIDDEN_TAIL Q4X_IDXDBG Q4X_IDXW Q4X_INDEX Q4X_KEEP Q4X_KV_QUANT Q4X_KV_QUANT_ACK Q4X_LOG_DRAFT_EXPERTS Q4X_LOOP_DEPTH Q4X_LOOP_DIR Q4X_LOOP_MIX Q4X_LOOP_MIX_DEVICE Q4X_LOOP_PASS_BANKS Q4X_LOOP_REQUIRED Q4X_LOOP_SHA256 Q4X_MEM_CACHE Q4X_MISSPAR Q4X_MISS_LOG Q4X_MTP Q4X_MTP_TRACE Q4X_NOSYNC Q4X_PACK Q4X_PACK_CHECK Q4X_PLE_PREFETCH Q4X_PREFILL Q4X_PRELOAD Q4X_PROF Q4X_PROFILE Q4X_RAM_EXCL Q4X_RAM_GB Q4X_SEL Q4X_SEQ Q4X_SLOW Q4X_SOFT Q4X_SOFT_K Q4X_SOFT_NORM Q4X_SOFT_OUT Q4X_SPARSE Q4X_SPEC Q4X_SPEC_P Q4X_STDIN Q4X_STOP Q4X_TMAX Q4X_UNFUSED Q4X_VEC Q4X_VEC_IDS Q4X_WARM Q4X_WARM_PCT Q4X_ZC BARO_SERVE BARO_PACK)
for k in "${knobs[@]}"; do unset "$k" || true; done
export Q4X_DEVARG=1 Q4X_PLE_PREFETCH=1 Q4X_WARM="$warm" Q4X_WARM_PCT=95 Q4X_TMAX="$gate_tmax"
export Q4X_MEM_CACHE=0 Q4X_LOOP_REQUIRED=0 Q4X_LOOP_MIX=0 Q4X_NOSYNC=0 Q4X_PREFILL=0 Q4X_SPEC=0

dump_env() {
    local label=$1; shift
    {
        echo "arm $label"
        local k
        for k in "${knobs[@]}"; do
            if [[ -v $k ]]; then printf '%s=%s\n' "$k" "${!k}"; else printf '%s=<unset>\n' "$k"; fi
        done
        echo "gate Q4X_BENCH_SPEC=$gate_bench_spec EXPLORE=$explore MIN_TOK_S=$minimum"
        for kv in "$@"; do echo "arm-env $kv"; done
    } >> "$out/arm-env.txt"
}

rm -f -- "$out/receipt.txt" "$out/reference.sha256" "$out/arm-env.txt"
gpu-wait gpu > "$out/gpu.txt"
sha256sum "$engine" > "$out/engine.sha256"
if [[ -n "$reference" ]]; then
    reference_hash=$(sha256sum < "$reference")
    printf '%s  %s\n' "${reference_hash%% *}" "$reference" > "$out/reference.sha256"
fi
prompt=(760 6511 314 9338 369)

dump_env protocol "BARO_SERVE=1" "BARO_PACK=$model" "Q4X_TMAX=$gate_tmax"
env BARO_SERVE=1 BARO_PACK="$model" Q4X_TMAX="$gate_tmax" "$engine" > "$out/protocol.log" 2>&1 <<JSON ||
{"id":1,"prompt":[248320],"n":1}
{"id":2,"prompt":[760],"n":$((gate_tmax + 1))}
{"id":3,"prompt":[760,6511,314,9338,369],"n":1}
JSON
    fail protocol "engine exited, see $out/protocol.log"
rg -Fq '{"id":1,"error":"prompt token outside the vocabulary"}' "$out/protocol.log" ||
    fail protocol "out-of-range token was not rejected"
rg -Fq '{"id":2,"error":"prompt+n exceeds tmax '"$gate_tmax"'"}' "$out/protocol.log" ||
    fail protocol "excess length was not rejected"
rg -Fq '{"id":3,"done":true,"n":1,' "$out/protocol.log" ||
    fail protocol "valid request after errors did not complete"

run() {
    local arm=$1; shift
    dump_env "$arm" "$@"
    env "$@" "$engine" "$model" 256 "${prompt[@]}" > "$out/$arm.log" 2>&1 ||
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

run greedy Q4X_SPEC=0 Q4X_PREFILL=0 Q4X_TMAX="$gate_tmax"
if [[ -n "$reference" ]]; then
    [[ $(sha256sum < "$out/greedy.ids") == "$reference_hash" ]] ||
        fail greedy "reference token mismatch"
fi
run prefill Q4X_PREFILL=1 Q4X_SPEC=0 Q4X_TMAX="$gate_tmax"
run spec Q4X_MTP="$model" Q4X_SPEC="$gate_bench_spec" Q4X_SPEC_P="$gate_spec_p" Q4X_PREFILL=0 Q4X_TMAX="$gate_tmax"
run greedy2 Q4X_SPEC=0 Q4X_PREFILL=0 Q4X_TMAX="$gate_tmax"
for arm in prefill spec greedy2; do
    cmp -s "$out/greedy.ids" "$out/$arm.ids" || fail "$arm" "greedy token mismatch"
done

verdict=$(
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
        printf "Speculative decode: %.2f tok/s\n", rate
        if (rate <= minimum) {
            printf "FAIL throughput: %.2f tok/s must exceed %.2f tok/s\n", rate, minimum
            exit 1
        }
    }
' "$out/spec.log") || { echo "$verdict" >&2; fail throughput "see spec.log"; }
if [[ -n "$reference" ]]; then
    printf 'PASS parity: prefill and speculative decode match all 256 greedy IDs\n%s\n' "$verdict" > "$out/receipt.txt"
else
    printf 'UNVERIFIED (EXPLORE=1, no REFERENCE_IDS): arms agree with each other, no reference check\n%s\n' "$verdict" > "$out/receipt.txt"
fi
{ echo "engine_sha256 $(awk '{print $1}' "$out/engine.sha256")"; echo "git_rev $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"; cat "$out/arm-env.txt"; } >> "$out/receipt.txt"
cat "$out/receipt.txt"
if [[ -z "$reference" ]]; then exit 3; fi
