#!/usr/bin/env bash
# E11b sensitivity arm (AMDHQ 06 "## E11b:", amendment 2026-09-24 (3)): arms 0 and
# K at layers 16, 23, 31 on the 100 countries dev items, one gpu-wait job, then
# per-layer scoring and the changed-vs-arm-0 count on the CPU.
#   GATE_DRYRUN=1 E11B_DRY_RECORDS=<records.jsonl> bench/e11b-sens.sh
# runs every post-GPU step on replayed records and never queues.
# EXPLORE=1 skips the preflight check; the verdict is then capped at UNVERIFIED, exit 3.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
ITEMS=${E11B_ITEMS:-bench/e11b/items.jsonl}
PACK=${E11B_PACK:-.work/e11b-qwythos-pack}
BANK=${E11B_BANK:?E11B_BANK: the countries dev graft bank (stage B reads it for its size check)}
BIN=${E11B_BIN:-.work/e11b/harness}
SCORE=${E11B_SCORE:-.work/e11b/score}
OUT=${E11B_OUT:-.work/e11b/sens-2026-09-24}
LAYERS=16,23,31
TIMEOUT=${E11B_TIMEOUT:-600}
EXPLORE=${EXPLORE:-0}

fail() { echo "FAIL $1: $2"; exit 1; }

post() {
    local records=$1
    [ -s "$records" ] || fail post "$records empty"
    : >"$OUT/changed.tsv"
    for L in ${LAYERS//,/ }; do
        local f="$OUT/k-$L.records.jsonl"
        jq -c --argjson l "$L" 'select(.L == null or .L == $l)' "$records" >"$f"
        local n0 nk
        n0=$(jq -s 'map(select(.arm == "0")) | length' "$f")
        nk=$(jq -s 'map(select(.arm == "K")) | length' "$f")
        [ "$n0" = 100 ] && [ "$nk" = 100 ] || fail post "L$L has $n0 arm-0 and $nk K records, want 100 each"
        mkdir -p "$OUT/scores/k-$L"
        "$SCORE" "$f" "$ITEMS" "$OUT/scores/k-$L" >"$OUT/scores/k-$L/score.log" 2>&1 \
            || fail "score L$L" "$OUT/scores/k-$L/score.log"
        local changed
        changed=$(jq -rs 'map(select(.arm == "0")) as $z | ($z | map({(.item): .out}) | add) as $o
            | map(select(.arm == "K") | select(.out != $o[.item])) | length' "$f")
        printf '%s\t%s\n' "$L" "$changed" >>"$OUT/changed.tsv"
    done
    {
        echo "# E11b sensitivity arm, countries dev"
        echo
        for L in ${LAYERS//,/ }; do
            echo "## L = $L (K outputs differing from arm 0: $(awk -v l="$L" '$1 == l { print $2 }' "$OUT/changed.tsv")/100)"
            echo
            cat "$OUT/scores/k-$L/table.md"
            echo
        done
    } >"$OUT/tables.md"
    local row d lo
    row=$(jq -c '.[] | select(.arm == "K")' "$OUT/scores/k-16/table.json")
    d=$(jq -r '.delta_vs_0' <<<"$row"); lo=$(jq -r '.lower95' <<<"$row")
    if awk -v d="$d" -v lo="$lo" 'BEGIN { exit !(d >= 0.20 && lo > 0) }'; then
        echo "verdict=CARRIES d=$d lower95=$lo" >"$OUT/verdict.txt"
    else
        echo "verdict=INERT d=$d lower95=$lo" >"$OUT/verdict.txt"
    fi
    cat "$OUT/verdict.txt"
}

mkdir -p "$OUT"

if [ "${GATE_DRYRUN:-0}" = 1 ]; then
    [ -x "$SCORE" ] || fail dryrun "scorer $SCORE not built"
    post "${E11B_DRY_RECORDS:?E11B_DRY_RECORDS: replay records for the dry run}"
    echo "PASS gate-dryrun: post-GPU steps ran on $E11B_DRY_RECORDS"
    exit 0
fi

if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
    [ -f "$ITEMS" ] || fail items "$ITEMS missing"
    [ -f "$PACK/pack.bin" ] || fail pack "$PACK/pack.bin missing"
    [ -f "$BANK" ] || fail bank "$BANK missing"
    [ -x ./.venv/bin/mojo ] || fail setup "./.venv/bin/mojo missing"
    mkdir -p "$(dirname "$BIN")" "$(dirname "$SCORE")" .work/shim-build
    if [ ! -f .work/shim-build/libamarbaro_shim.so ]; then
        { cmake -S shim -B .work/shim-build -DCMAKE_BUILD_TYPE=Release && cmake --build .work/shim-build -j; } \
            >"$OUT/shim-build.log" 2>&1 || fail shim "$OUT/shim-build.log"
    fi
    ./.venv/bin/mojo build --target-accelerator gfx1100 bench/e11b/e11b_harness.mojo -o "$BIN" \
        -I . -I kernels -I serve -I bench \
        -Xlinker -L.work/shim-build -Xlinker -lamarbaro_shim -Xlinker -rpath \
        -Xlinker "$ROOT/.work/shim-build" >"$OUT/harness-build.log" 2>&1 \
        || fail build "$OUT/harness-build.log"
    ./.venv/bin/mojo build bench/e11b/score.mojo -I . -o "$SCORE" >"$OUT/score-build.log" 2>&1 \
        || fail build "$OUT/score-build.log"
    [ "${E11B_BUILD_ONLY:-0}" = 1 ] && { echo "PASS build: $BIN $SCORE"; exit 0; }
    [ -z "$(git status --porcelain)" ] || fail tree "uncommitted changes; run from a clean checkout"
    if [ "$EXPLORE" = 1 ]; then
        echo "EXPLORE=1: preflight check skipped, verdict capped at UNVERIFIED" >"$OUT/preflight.log"
    else
        bench/preflight.sh --check >"$OUT/preflight.log" 2>&1 || fail preflight "$OUT/preflight.log"
    fi
    gpu-wait list >"$OUT/queue-before.log" 2>&1 || fail queue "$OUT/queue-before.log"
    exec gpu-wait run --priority 20 --vram 22 --timeout "$TIMEOUT" -- env \
        E11B_BIN="$BIN" E11B_SCORE="$SCORE" E11B_PACK="$PACK" E11B_ITEMS="$ITEMS" E11B_BANK="$BANK" \
        E11B_OUT="$OUT" EXPLORE="$EXPLORE" E11B_PACK_SHA="$(sha256sum "$PACK/pack.bin" | cut -d' ' -f1)" \
        E11B_COMMIT="$(git rev-parse --short HEAD)" "$0"
fi

echo "${GPU_WAITING_ROOM_JOB}" >"$OUT/gpu-wait-job.txt"
mkdir -p "$OUT/stage"
env E11B_STAGE=B E11B_ITEMS="$ITEMS" E11B_OUT="$OUT/stage" E11B_SPLIT=dev E11B_GAME=countries \
    E11B_LIMIT=0 E11B_ARMS=0,K E11B_LAYERS="$LAYERS" E11B_BANK="$BANK" \
    E11B_PACK_SHA="$E11B_PACK_SHA" E11B_COMMIT="$E11B_COMMIT" E11B_DIRTY="" \
    BARO_PACK="$PACK" "$BIN" >"$OUT/stage/run.log" 2>&1 || fail stage "$OUT/stage/run.log"
grep -q '^E11B stage B OK' "$OUT/stage/run.log" || fail stage "no OK line in $OUT/stage/run.log"
post "$OUT/stage/records.jsonl"
if [ "$EXPLORE" = 1 ]; then
    echo "UNVERIFIED e11b-sens (explore=1, preflight skipped): $(cat "$OUT/verdict.txt")"
    exit 3
fi
echo "PASS e11b-sens: $OUT/tables.md"
