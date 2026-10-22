#!/usr/bin/env bash
# Flash-slim decode A/B (bench/flash-slim-decode-protocol.md): full Flash (A) vs a Q4X_KEEP keep set (B), teacher-forced
# decode on 20 fresh in-domain prompts (bench/flash-slim-prompts.sh OUT decode), one q4x process per prompt per arm,
# order alternating per prompt, one gpu-wait job. Per run: gen ms/token, expert misses, argmax ids, wall, RSS, RAM,
# VRAM. Summary: median ms/token per arm and ratio, misses per token, B-vs-A argmax agreement over forced positions.
# usage: bench/flash-slim-decode-ab.sh OUT_DIR KEEP_FILE [N_PROMPTS]
set -euo pipefail
OUT=${1:?out dir}; KEEP=${2:?keep file}; NP=${3:-20}
REPO=$(cd "$(dirname "$0")/.." && pwd)
GGUF=${Q4X_GGUF:-$HOME/Models/qwen3.8-flash-next-gsq/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
BIN=${Q4X_BIN:-.work/flash-slim/q4x}
PD=${FLASH_SLIM_PROMPTS:-.work/flash-slim/prompts}/decode
NG=64
cd "$REPO"
if [ -z "${FLASH_SLIM_DEC_INNER:-}" ]; then
  mkdir -p "$OUT"
  for f in "$BIN" "$KEEP" "$PD/s00.prompt" "$PD/p09.force"; do [ -e "$f" ] || { echo "FAIL preflight: $f missing"; exit 1; }; done
  kept=$(grep -v '^#' "$KEEP" | wc -l)
  { echo "date $(date -Is)"; echo "commit $(git rev-parse HEAD)"; echo "binary $BIN sha256 $(sha256sum "$BIN" | cut -c1-16)"
    echo "gguf $GGUF size $(stat -c %s "$GGUF")"; echo "keep $KEEP lines $kept sha256 $(sha256sum "$KEEP" | cut -c1-16)"
    echo "prompts $PD n $NP ngen $NG engA=full engB=Q4X_KEEP($kept)"; } > "$OUT/receipt.txt"
  rc=0
  gpu-wait run --vram 20 --timeout 1800 -- env FLASH_SLIM_DEC_INNER=1 Q4X_GGUF="$GGUF" Q4X_BIN="$BIN" FLASH_SLIM_PROMPTS="${PD%/decode}" \
    HOME="$HOME" bash "$REPO/bench/flash-slim-decode-ab.sh" "$OUT" "$KEEP" "$NP" || rc=$?
  gpu-wait stats --days 1 | tail -3 >> "$OUT/receipt.txt"
  [ $rc = 0 ] || { echo "FAIL job rc $rc, see $OUT/receipt.txt"; exit $rc; }
  awk '/^run / { a = $3; ms[a] = ms[a] " " $5; mis[a] += $7; tok[a] += $9 }
       /^agree / { ag += $3; n += $5 }
       END { for (a in ms) { k = split(substr(ms[a], 2), v, " "); asort(v); med[a] = (k % 2) ? v[(k + 1) / 2] : (v[k / 2] + v[k / 2 + 1]) / 2
               printf "arm %s median gen ms/token %.3f (n=%d) misses/token %.3f\n", a, med[a], k, mis[a] / tok[a] }
             printf "RATIO B/A median ms/token %.4f misses/token %.4f\n", med["B"] / med["A"], (mis["B"] / tok["B"]) / (mis["A"] / tok["A"])
             printf "AGREE B vs A argmax %d of %d = %.2f%%\n", ag, n, 100 * ag / n }' "$OUT/receipt.txt" | tee -a "$OUT/receipt.txt"
  exit 0
fi

export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=2
vram() { for d in /sys/class/drm/card*/device; do [ -f $d/mem_info_vram_total ] && awk -v t=$(cat $d/mem_info_vram_total) -v u=$(cat $d/mem_info_vram_used) 'BEGIN { if (t > 20e9) printf "%.2f", (t - u) / 2^30 }'; done; }
ram() { awk '/MemAvailable/ { printf "%.1f", $2 / 2^20 }' /proc/meminfo; }
kept=$(grep -v '^#' "$KEEP" | wc -l)
fail=0; names=""
i=0
for pf in $(ls "$PD"/*.prompt | head -n "$NP"); do
  b=$(basename "$pf" .prompt); force=$(cat "$PD/$b.force"); n=$(awk '{print NF}' "$pf")
  if [ $((i % 2)) = 0 ]; then order="A B"; else order="B A"; fi
  i=$((i + 1))
  for arm in $order; do
    log=$OUT/$b.$arm.log
    if [ $arm = B ]; then envs="Q4X_KEEP=$KEEP"; else envs=""; fi
    if ! env Q4X_TMAX=512 Q4X_FORCE="$force" $envs /usr/bin/time -f 'wall %e s rss %M KB' "$BIN" "$GGUF" $NG $(cat "$pf") > "$log" 2>&1; then
      fail=$((fail + 1)); names="$names $b.$arm"; continue
    fi
    if [ $arm = B ]; then grep -q "^q4x: keep $kept of 24576 " "$log" || { echo "FAIL $b.B: keep $kept not read back" | tee -a "$OUT/receipt.txt"; exit 1; }
    else ! grep -q "^q4x: keep" "$log" || { echo "FAIL $b.A: a keep line in the full arm" | tee -a "$OUT/receipt.txt"; exit 1; }; fi
    ids=$(grep '^ids ' "$log" | cut -d' ' -f2-); nid=$(wc -w <<< "$ids")
    [ "$nid" = $NG ] || { echo "FAIL $b.$arm: $nid ids, want $NG" | tee -a "$OUT/receipt.txt"; exit 1; }
    echo "$ids" > "$OUT/$b.$arm.ids"
    ms=$(grep '^gen ms/token' "$log" | awk '{print $3}'); mis=$(grep '^expert misses' "$log" | awk '{print $3}')
    tok=$((n + NG))
    echo "run $b $arm ms $ms misses $mis tokens $tok | $(grep '^wall' "$log") | ram_avail_gb $(ram) vram_free_gb $(vram)" >> "$OUT/receipt.txt"
  done
  if [ -s "$OUT/$b.A.ids" ] && [ -s "$OUT/$b.B.ids" ]; then
    paste -d'\n' "$OUT/$b.A.ids" "$OUT/$b.B.ids" | awk -v b=$b 'NR == 1 { split($0, a, " ") } NR == 2 { k = split($0, c, " "); for (j = 1; j <= k; j++) s += (a[j] == c[j]); print "agree " b " " s " of " k }' >> "$OUT/receipt.txt"
  fi
done
if [ "$fail" -gt 0 ]; then echo "FAIL $fail/$((2 * NP)) runs:$names" | tee -a "$OUT/receipt.txt"; exit 1; fi
echo "job PASS $((2 * NP))/$((2 * NP)) runs" >> "$OUT/receipt.txt"
