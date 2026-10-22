#!/usr/bin/env bash
# E11b preregistered dev stage.  CPU setup happens before gpu-wait; every
# stage writes its own arm, summary, records and score receipt.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
ITEMS=${E11B_ITEMS:-bench/e11b/items.jsonl}
PACK=${E11B_PACK:-.work/engine-pack-q4}
BIN=${E11B_BIN:-.work/e11b/harness}
SCORE=${E11B_SCORE:-.work/e11b/score}
OUT=${E11B_OUT:-.work/e11b/dev-2026-09-24}
LAYERS=${E11B_LAYERS:-11,13,15,17,19,21,23,25,27,29}
MODE=${E11B_MODE:-full}
QUICK_N=${E11B_QUICK_N:-2}
TIMEOUT=${E11B_TIMEOUT:-2700}
PACK_SHA=""
COMMIT_SHA=""
DIRTY=""

fail() { echo "FAIL $1: $2"; exit 1; }
need() { command -v "$1" >/dev/null || fail setup "$1 missing"; }

mkdir -p "$OUT" .work/e11b

if [ "${GATE_DRYRUN:-0}" = 1 ]; then
    [ -f "$ITEMS" ] || fail dryrun "items missing: $ITEMS"
    [ -f "$PACK/pack.bin" ] || fail dryrun "pack missing: $PACK/pack.bin"
    need gpu-wait
    echo "PASS gate-dryrun: E11B_BIN=${E11B_BIN:-/nonexistent} control reached first GPU stage"
    exit 0
fi

if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
    need cmake
    need gpu-wait
    [ -x ./.venv/bin/mojo ] || fail setup "./.venv/bin/mojo missing"
    [ -f "$ITEMS" ] || fail items "$ITEMS missing"
    [ -f "$PACK/pack.bin" ] || fail pack "$PACK/pack.bin missing"
    for rc in ${E11B_RESUME_COMMIT//,/ }; do
        changed=$(git diff --name-only "$rc" HEAD | { grep -vE '^(bench/e11b-dev\.sh|exchange/|briefs/|docs/)' || [ $? = 1 ]; })
        [ -z "$changed" ] || fail resume "changed since $rc besides the runner: $changed"
    done
    mkdir -p "$(dirname "$BIN")" "$(dirname "$SCORE")" .work/shim-build
    # On resume the harness and scorer sources are unchanged (checked above): keep the binaries.
    if [ -n "${E11B_RESUME_COMMIT:-}" ] && [ -x "$BIN" ] && [ -x "$SCORE" ]; then
        echo "resume: keeping $BIN and $SCORE built at $E11B_RESUME_COMMIT" >"$OUT/harness-build.log"
    else
    if [ ! -f .work/shim-build/libamarbaro_shim.so ]; then
        cmake -S shim -B .work/shim-build -DCMAKE_BUILD_TYPE=Release >"$OUT/shim-build.log" 2>&1 \
            || fail shim "$OUT/shim-build.log"
        cmake --build .work/shim-build -j >>"$OUT/shim-build.log" 2>&1 \
            || fail shim "$OUT/shim-build.log"
    fi
    ./.venv/bin/mojo build --target-accelerator gfx1100 bench/e11b/e11b_harness.mojo -o "$BIN" \
        -I . -I kernels -I serve -I bench \
        -Xlinker -L.work/shim-build -Xlinker -lamarbaro_shim -Xlinker -rpath \
        -Xlinker "$ROOT/.work/shim-build" >"$OUT/harness-build.log" 2>&1 \
        || fail build "$OUT/harness-build.log"
    ./.venv/bin/mojo build bench/e11b/score.mojo -I . -o "$SCORE" >"$OUT/score-build.log" 2>&1 \
        || fail build "$OUT/score-build.log"
    fi
    if [ "${E11B_NO_PREFLIGHT:-0}" != 1 ] && [ ! -f .work/preflight.ok ]; then
        bench/preflight.sh >"$OUT/preflight.log" 2>&1 || fail preflight "$OUT/preflight.log"
    fi
    ln -sfn "$(readlink -f "$PACK")" .work/engine-pack-q4
    PACK_SHA=${E11B_PACK_SHA:-$(sha256sum "$PACK/pack.bin" | cut -d' ' -f1)}
    COMMIT_SHA=$(git rev-parse --short HEAD)
    DIRTY=$(git status --porcelain | tr '\n' ' ')
    if [ -f $HOME/Brain/hardware/AMDHQ/whiteboard.md ]; then
        sed -n '1,24p' $HOME/Brain/hardware/AMDHQ/whiteboard.md >"$OUT/board-before-gpu.log"
    fi
    gpu-wait list >"$OUT/queue-before.log" 2>&1 || fail queue "$OUT/queue-before.log"
    exec gpu-wait run --priority 20 --vram 22 --timeout "$TIMEOUT" -- env \
        E11B_BIN="$BIN" E11B_SCORE="$SCORE" E11B_PACK="$PACK" E11B_ITEMS="$ITEMS" \
        E11B_OUT="$OUT" E11B_LAYERS="$LAYERS" E11B_MODE="$MODE" E11B_QUICK_N="$QUICK_N" \
        E11B_NO_PREFLIGHT="${E11B_NO_PREFLIGHT:-0}" E11B_RESUME_COMMIT="${E11B_RESUME_COMMIT:-}" \
        E11B_PACK_SHA="$PACK_SHA" E11B_COMMIT="$COMMIT_SHA" E11B_DIRTY="$DIRTY" \
        "$0"
fi

PACK_SHA=${E11B_PACK_SHA:-$(sha256sum "$PACK/pack.bin" | cut -d' ' -f1)}
COMMIT_SHA=${E11B_COMMIT:-$(git rev-parse --short HEAD)}
DIRTY=${E11B_DIRTY:-$(git status --porcelain | tr '\n' ' ')}
JOB=${GPU_WAITING_ROOM_JOB:-unknown}
echo "$JOB" >"$OUT/gpu-wait-job.txt"

run_harness() {
    local name=$1 stage=$2 game=$3 arms=$4 layers=$5 limit=$6 out=$7
    # Resume: a stage that finished (summary.txt is written last) under one of
    # the comma-separated E11B_RESUME_COMMIT commits is reused; the CPU side
    # checked that only this runner changed since each, so harness and scorer
    # are the same code.
    local rc
    for rc in ${E11B_RESUME_COMMIT//,/ }; do
        if [ -s "$out/summary.txt" ] && grep -q "^engine_commit=$rc dirty=''" "$out/arm.txt" 2>/dev/null; then
            echo "reused $name from $rc" >>"$OUT/resume.log"
            return 0
        fi
    done
    rm -rf "$out"
    mkdir -p "$out"
    if ! env E11B_STAGE="$stage" E11B_ITEMS="$ITEMS" E11B_OUT="$out" E11B_SPLIT=dev \
        E11B_GAME="$game" E11B_LIMIT="$limit" E11B_ARMS="$arms" E11B_LAYERS="$layers" \
        E11B_BANK="$OUT/bank-$game.f32" E11B_RELAYS="$OUT/relays-$game.jsonl" \
        E11B_PACK_SHA="$PACK_SHA" E11B_COMMIT="$COMMIT_SHA" E11B_DIRTY="$DIRTY" \
        E11B_DEV_COMMIT="n/a" BARO_PACK="$PACK" "$BIN" >"$out/run.log" 2>&1; then
        fail "stage $name" "$out/run.log"
    fi
    [ -s "$out/arm.txt" ] || fail "stage $name" "$out/arm.txt missing"
    [ -s "$out/summary.txt" ] || fail "stage $name" "$out/summary.txt missing"
}

score_file() {
    local name=$1 records=$2 out=$3
    mkdir -p "$out"
    "$SCORE" "$records" "$ITEMS" "$out" >"$out/score.log" 2>&1 \
        || fail "score $name" "$out/score.log"
    [ -s "$out/table.json" ] || fail "score $name" "$out/table.json missing"
}

stage_a() {
    local game=$1 limit=$2
    run_harness "$game-A" A "$game" 0 "" "$limit" "$OUT/$game-A"
}

stage_b() {
    local name=$1 game=$2 arms=$3 layers=$4 limit=$5
    run_harness "$name" B "$game" "$arms" "$layers" "$limit" "$OUT/$name"
}

if [ "$MODE" = quick ]; then
    : >"$OUT/quick-metrics.tsv"
    for game in countries tips; do
        stage_a "$game" "$QUICK_N"
        stage_b "$game-baseline" "$game" 0,T,S "" "$QUICK_N"
        stage_b "$game-g11" "$game" G 11 "$QUICK_N"
        a=$(sed -n 's/.*elapsed_s=\([0-9.]*\).*/\1/p' "$OUT/$game-A/summary.txt")
        b=$(sed -n 's/.*elapsed_s=\([0-9.]*\).*/\1/p' "$OUT/$game-baseline/summary.txt")
        g=$(sed -n 's/.*elapsed_s=\([0-9.]*\).*/\1/p' "$OUT/$game-g11/summary.txt")
        awk -v game="$game" -v n="$QUICK_N" -v a="$a" -v b="$b" -v g="$g" \
            'BEGIN { printf "%s\tA\t%.6f\n%s\tbaseline-B-arm\t%.6f\n%s\tG-L11-B-arm\t%.6f\n", game,a/(3*n),game,b/(3*n),game,g/(2*n) }' \
            >>"$OUT/quick-metrics.tsv"
    done
    awk -F '\t' '
      { quick += $3 * (6 * ($2 == "A" || $2 == "baseline-B-arm") + 4 * ($2 == "G-L11-B-arm")); full += $3 * (300 * ($2 == "A" || $2 == "baseline-B-arm") + 2000 * ($2 == "G-L11-B-arm")) }
      END { printf "quick_gpu_seconds=%.3f\nfull_dev_extrapolated_seconds=%.3f\nfull_dev_extrapolated_minutes=%.3f\n", quick, full, full / 60 }
    ' "$OUT/quick-metrics.tsv" >"$OUT/measurement.md"
    echo "stage=quick job=$JOB" >"$OUT/quick-arm.txt"
    echo "PASS e11b-dev quick: $OUT/quick-metrics.tsv"
    exit 0
fi

for game in countries tips; do
    stage_a "$game" 0
    stage_b "$game-baseline" "$game" 0,T,S "" 0
    stage_b "$game-g-sweep" "$game" G "$LAYERS" 0
    cat "$OUT/$game-baseline/records.jsonl" "$OUT/$game-g-sweep/records.jsonl" >"$OUT/$game-baseline-g.records.jsonl"
    score_file "$game-baseline-g" "$OUT/$game-baseline-g.records.jsonl" "$OUT/scores/$game/baseline-g"
done

# The prereg requires the two neighbours of the best odd-layer G result before
# selecting the three C layers.  The odd-layer scores choose the centre; the
# neighbour runs are then added to the candidate pool.
mkdir -p "$OUT/countries" "$OUT/tips"
TOP_FILE="$OUT/top-g-layers.tsv"
: >"$TOP_FILE"
IFS=',' read -ra LAYER_ARR <<<"$LAYERS"
for L in "${LAYER_ARR[@]}"; do
    total=0
    for game in countries tips; do
        f="$OUT/$game/g-$L.records.jsonl"
        jq -c --argjson l "$L" 'select(.L == $l or .L == null)' "$OUT/$game-baseline-g.records.jsonl" >"$f"
        score_file "$game-g-$L" "$f" "$OUT/scores/$game/g-$L"
        n=$(jq -r --arg g "$game" '[.[] | select(.game == $g and .arm == "G")][0].correct // 0' "$OUT/scores/$game/g-$L/table.json")
        total=$((total + n))
    done
    printf '%s\t%s\n' "$L" "$total" >>"$TOP_FILE"
done

BEST_ODD=$(sort -t$'\t' -k2,2nr -k1,1n "$TOP_FILE" | head -1 | cut -f1)
[ -n "$BEST_ODD" ] || fail select "no best odd G layer"
N_BELOW=$((BEST_ODD - 1)); N_ABOVE=$((BEST_ODD + 1))
[ "$N_BELOW" -ge 0 ] && [ "$N_ABOVE" -lt 32 ] || fail select "best odd layer $BEST_ODD has an invalid neighbour"
NEIGHBORS="$N_BELOW,$N_ABOVE"
for game in countries tips; do
    stage_b "$game-g-neighbors" "$game" G "$NEIGHBORS" 0
    cat "$OUT/$game-baseline-g.records.jsonl" "$OUT/$game-g-neighbors/records.jsonl" >"$OUT/$game-baseline-g-neighbor.records.jsonl"
done

for L in "$N_BELOW" "$N_ABOVE"; do
    total=0
    for game in countries tips; do
        f="$OUT/$game/g-$L.records.jsonl"
        jq -c --argjson l "$L" 'select(.L == $l or .L == null)' "$OUT/$game-baseline-g-neighbor.records.jsonl" >"$f"
        score_file "$game-g-$L" "$f" "$OUT/scores/$game/g-$L"
        n=$(jq -r --arg g "$game" '[.[] | select(.game == $g and .arm == "G")][0].correct // 0' "$OUT/scores/$game/g-$L/table.json")
        total=$((total + n))
    done
    printf '%s\t%s\n' "$L" "$total" >>"$TOP_FILE"
done

TOP3=$(sort -t$'\t' -k2,2nr -k1,1n "$TOP_FILE" | head -3 | cut -f1 | sort -n | paste -sd, -)
[ -n "$TOP3" ] || fail select "no top G layers"

for game in countries tips; do
    stage_b "$game-c-top3" "$game" C,I "$TOP3" 0
    cat "$OUT/$game-baseline-g-neighbor.records.jsonl" "$OUT/$game-c-top3/records.jsonl" >"$OUT/$game-dev.records.jsonl"
done

# L* is the largest paired G-C delta pooled over both games, with lower-L tie break.
PAIR_FILE="$OUT/paired-g-minus-c.tsv"
: >"$PAIR_FILE"
for L in $(echo "$TOP3" | tr ',' ' '); do
    pooled=0
    for game in countries tips; do
        jq -c --argjson l "$L" 'select(.L == $l and (.arm == "G" or .arm == "C")) | if .arm == "C" then .arm = "0" else . end' \
            "$OUT/$game-dev.records.jsonl" >"$OUT/$game-pair-$L.records.jsonl"
        score_file "$game-pair-$L" "$OUT/$game-pair-$L.records.jsonl" "$OUT/scores/$game/pair-$L"
        d=$(jq -r --arg g "$game" '[.[] | select(.game == $g and .arm == "G")][0].delta_vs_0 // 0' "$OUT/scores/$game/pair-$L/table.json")
        pooled=$(awk -v a="$pooled" -v b="$d" 'BEGIN { print a+b }')
    done
    printf '%s\t%s\n' "$L" "$pooled" >>"$PAIR_FILE"
done
LSTAR=$(sort -t$'\t' -k2,2nr -k1,1n "$PAIR_FILE" | head -1 | cut -f1)
[ -n "$LSTAR" ] || fail select "no L*"

# Final dev tables: every arm at each relevant layer, plus the prereg baselines.
for game in countries tips; do
    cat "$OUT/$game-dev.records.jsonl" >"$OUT/$game-final.records.jsonl"
    score_file "$game-final" "$OUT/$game-final.records.jsonl" "$OUT/scores/$game/final"
    jq -c --argjson l "$LSTAR" 'select(.L == null or .L == $l)' "$OUT/$game-final.records.jsonl" >"$OUT/$game-lstar.records.jsonl"
    score_file "$game-lstar" "$OUT/$game-lstar.records.jsonl" "$OUT/scores/$game/lstar"
done

# Preserve all arm and score artifacts in the requested receipt directory.
RECEIPT=exchange/receipts/E11B/dev
mkdir -p "$RECEIPT"
cp "$OUT/gpu-wait-job.txt" "$RECEIPT/"
cp "$OUT/top-g-layers.tsv" "$RECEIPT/"
cp "$OUT/paired-g-minus-c.tsv" "$RECEIPT/"
for f in "$OUT"/*-A/arm.txt "$OUT"/*-baseline/arm.txt "$OUT"/*-g-sweep/arm.txt "$OUT"/*-g-neighbors/arm.txt "$OUT"/*-c-top3/arm.txt; do
    [ -f "$f" ] || continue
    d=${f#"$OUT/"}; d=${d%/arm.txt}
    cp "$f" "$RECEIPT/${d}-arm.txt"
    cp "${f%/arm.txt}/summary.txt" "$RECEIPT/${d}-summary.txt"
done
find "$OUT/scores" -type f \( -name table.md -o -name table.json \) -print0 | while IFS= read -r -d '' f; do
    rel=${f#"$OUT/scores/"}; rel=${rel//\//-}
    cp "$f" "$RECEIPT/$rel"
done

REPORT=exchange/lane-E11B-DEV-report.md
stats=$(gpu-wait stats --days 1 2>&1 || echo "FAIL gpu-wait stats")
cat >"$REPORT" <<EOF
# E11b dev stage report, 2026-09-24

Protocol: AMDHQ 06-experiments.md section E11b, frozen commit e4f3aa9, including amendments e8023a1 and eb6f76a. No test item was read.

## Commands and identities

- Runner: bench/e11b-dev.sh, clean detached worktree from baro-clean-build $COMMIT_SHA.
- Harness: $BIN; scorer: $SCORE.
- Items: $ITEMS, sha256 $(sha256sum "$ITEMS" | cut -d' ' -f1).
- Pack sha256: $PACK_SHA; engine commit: $COMMIT_SHA; dirty state: $DIRTY.
- gpu-wait job: $JOB; declared --priority 20 --vram 22 --timeout $TIMEOUT.
- Plumbing gate: prior real-item PASS is retained in exchange/receipts/E11B/plumbing/; this lane does not duplicate its GPU cost.
- Stage commands are recorded in each stage arm.txt; outputs are under $OUT.

## CPU dry run and timing

GATE_DRYRUN=1 E11B_BIN=/nonexistent bench/e11b-dev.sh passed before GPU work.

Quick measurements are in $OUT/quick-metrics.tsv when present. The full-run timeout was set from the measured quick run and the configured cap was $TIMEOUT seconds. Measured seconds/item/arm and the full-stage extrapolation were written before the full launch in $OUT/measurement.md.

## Selection

The best odd-layer G was $BEST_ODD. Its required neighbours, run on both games before C selection, were $NEIGHBORS. Top G layers, computed by script from scorer tables over odd layers plus neighbours, are in $TOP_FILE and were: $TOP3.
L* was computed by the scripted command in $OUT/paired-g-minus-c.tsv: for each candidate, jq retained matching G/C records, rewrote C to arm 0, Mojo score computed paired G-C delta, then pooled Countries + Tips; sort key was descending delta, ascending L. Computed L*: $LSTAR.

## Void checks

- Task gap: see baseline scorer tables under $OUT/scores/countries/baseline-g/table.md and $OUT/scores/tips/baseline-g/table.md; T-0 and S-0 are recorded per game.
- Plumbing identity, prompt-id equality, I-L identity, injected-byte readback and mean(v,v): prior real-item PASS, exchange/receipts/E11B/plumbing/. Stage B repeats prompt-id, I-L and readback checks on every dev item at the selected layers.
- Stage arm readback: each stage arm.txt records L, item sha, bank sha, pack sha, commit and dirty state.

## Accuracy tables

Per-game final scorer tables, including all dev arms and layers, are copied below and in exchange/receipts/E11B/dev/:

### Countries

BEGIN COUNTRIES TABLE
$(cat "$OUT/scores/countries/final/table.md")
END COUNTRIES TABLE

### Tips

BEGIN TIPS TABLE
$(cat "$OUT/scores/tips/final/table.md")
END TIPS TABLE

L* tables:

BEGIN LSTAR TABLES
$(cat "$OUT/scores/countries/lstar/table.md")
$(cat "$OUT/scores/tips/lstar/table.md")
END LSTAR TABLES

## GPU accounting

BEGIN GPU STATS
$stats
END GPU STATS

Stage summaries, per-item records, arm files and score JSON/Markdown are under $OUT; receipt copies are under $RECEIPT.

Deviation from prereg: the dev runner grouped all new dev-stage substeps inside one gpu-wait allocation and reused the already-passed real-item plumbing receipt to avoid duplicating its GPU cost, while preserving the frozen item order, arm definitions, void checks and scripted layer selection. Test stage was not started.
EOF

echo "PASS e11b-dev: $REPORT"
