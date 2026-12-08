#!/usr/bin/env bash
# flash8-ab: identity and per-kernel time of trainer arms that differ only in the flash *8 kernels (LAT_FX, LAT_FQR).
#   flash8-ab.sh OUT_DIR CORPUS.u16 VOCAB BASE_BIN ARM_BIN... [-- MUTANT_BIN]      (one gpu-wait job; the script queues itself)
# 1 identity   every arm trains UPD (6) updates, seed 7, S2048 b8, warmup 0: params.f32 byte-equal to BASE_BIN's. The same
#              math in another order of independent work is the claim, so the check is bytes, not a tolerance.
# 2 mutant     MUTANT_BIN (LAT_FX bit 4: skips a tile that is not masked) must NOT be byte-equal.
# 3 kernels    rocprofv3 --kernel-trace --stats, PU (40) updates per arm, ROUNDS (2) rounds, order flipped each round:
#              mean time per launch of every flash kernel and the summed kernel time per update, per arm.
# Writes OUT/identity.txt, OUT/kernels.tsv "arm round kernel calls avg_us", OUT/summary.txt. Exit 0 only when 1 and 2 hold.
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=$(realpath -m "${1:?OUT_DIR}"); C=$(realpath "${2:?CORPUS}"); VO=$(realpath "${3:?VOCAB}"); shift 3
[ $# -ge 2 ] || fail usage "BASE_BIN ARM_BIN... [-- MUTANT_BIN]"
arms=(); mut=""
while [ $# -gt 0 ]; do if [ "$1" = -- ]; then mut=$(realpath "$2"); break; fi; [ -x "$1" ] || fail bin "$1"; arms+=("$(realpath "$1")"); shift; done
mkdir -p "$O"
if [ "${INJOB:-0}" = 0 ]; then
  echo "job: ${#arms[@]} arms x (${UPD:-6} updates + ${ROUNDS:-2} profiled runs of ${PU:-40} updates), about ${#arms[@]} x 60 s"
  gpu-wait run --vram 22 --mem 16 --timeout 1500 --timed --label flash8-ab -- env INJOB=1 UPD="${UPD:-6}" PU="${PU:-40}" ROUNDS="${ROUNDS:-2}" \
    bash "$(realpath "$0")" "$O" "$C" "$VO" "${arms[@]}" ${mut:+-- "$mut"} > "$O/job.log" 2>&1 || { tail -5 "$O/job.log"; fail job "see $O/job.log"; }
  cat "$O/summary.txt"; exit 0
fi
A="corpus=$C vocab=$VO seq=2048 lr=3e-4 cool=0.2 zinit=1"
: > "$O/identity.txt"; bad=0
det() { rm -rf "$O/det-$1"; mkdir -p "$O/det-$1"; "$2" toks "$UPD" 8 7 "$O/det-$1" 8 $A warmup=0 > "$O/det-$1.log" 2>&1 || fail det "$1 (see $O/det-$1.log)"; [ -s "$O/det-$1/params.f32" ] || fail det "$1: no params.f32"; }
i=0; for b in "${arms[@]}"; do n=$(basename "$b"); det "$n" "$b"
  if [ $i -gt 0 ]; then if cmp -s "$O/det-$n/params.f32" "$O/det-$(basename "${arms[0]}")/params.f32"; then echo "PASS identity $n == $(basename "${arms[0]}") ($UPD updates, $(stat -c %s "$O/det-$n/params.f32") bytes)"; else echo "FAIL identity $n: $(cmp "$O/det-$n/params.f32" "$O/det-$(basename "${arms[0]}")/params.f32" 2>&1 | head -1)"; bad=1; fi >> "$O/identity.txt"; fi
  i=$((i + 1)); done
if [ -n "$mut" ]; then det mutant "$mut"
  if cmp -s "$O/det-mutant/params.f32" "$O/det-$(basename "${arms[0]}")/params.f32"; then echo "FAIL mutant: a skipped unmasked tile left the parameters byte-equal (the identity check is blind)"; bad=1; else echo "PASS mutant differs from the base"; fi >> "$O/identity.txt"; fi
: > "$O/kernels.tsv"
for r in $(seq "$ROUNDS"); do
  order=("${arms[@]}"); if [ $((r % 2)) = 0 ]; then order=(); for ((k=${#arms[@]}-1; k>=0; k--)); do order+=("${arms[k]}"); done; fi
  for b in "${order[@]}"; do n=$(basename "$b"); d=$O/prof-$n-$r; rm -rf "$d"
    /opt/rocm/bin/rocprofv3 --kernel-trace --stats -f csv -d "$d" -- "$b" toks "$PU" 8 1 - 8 $A warmup=30 warm=10 > "$d.log" 2>&1 || fail prof "$n round $r (see $d.log)"
    st=$(awk '/^STEADY/{print $3}' "$d.log")
    awk -F, -v a="$n" -v r="$r" 'NR > 1 {gsub(/"/, "", $1); k = $1; sub(/^lops_/, "", k); sub(/_k_.*/, "_k", k); sub(/8t_k$/, "8_k", k); sub(/_kernel_rdna.*/, "", k); c[k] += $2; t[k] += $3}
      END {for (k in c) printf "%s\t%s\t%s\t%d\t%.1f\t%.3f\n", a, r, k, c[k], t[k] / c[k] / 1e3, t[k] / 1e6}' "$d"/*/*_kernel_stats.csv >> "$O/kernels.tsv"
    printf '%s\t%s\tSTEADY\t0\t%s\t0\n' "$n" "$r" "$st" >> "$O/kernels.tsv"
  done
done
{ cat "$O/identity.txt"; echo "mean us per launch (and total kernel ms per update, all kernels; STEADY ms under the profiler), $ROUNDS rounds x $PU updates:"
  awk -F'\t' -v pu="$PU" '{k = $1 SUBSEP $3; s[k] += $5; n[k]++; arm[$1] = 1; if ($3 != "STEADY") tot[$1] += $6 / pu}
    END {for (a in arm) {printf "%-6s", a; split("flash_fwd8_k flash_dq8_k flash_dkv8_k STEADY", o, " "); for (i = 1; i <= 4; i++) printf " %s %.1f", o[i], s[a SUBSEP o[i]] / n[a SUBSEP o[i]]; printf " | kernel ms/update %.2f\n", tot[a] / '"$ROUNDS"'}}' "$O/kernels.tsv" | sort -u; } > "$O/summary.txt"
cat "$O/summary.txt"
[ $bad = 0 ] && echo "PASS flash8-ab identity" || fail identity "see $O/identity.txt"
