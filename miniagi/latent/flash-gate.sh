#!/usr/bin/env bash
# flash-gate.sh OUT: flash attention (LAT_OPT bit 4194304) checks, inside ONE gpu-wait job holding the card.
# 1-2 grad-gate per tensor vs exact=1 (fp32 GEMMs + fp32 reference attention attn_ref_*): S48 bytes arm (flash is one segment: the text arm generation eval is multi-segment)
# (B48 binary), S512 bytes (B512, B=4: the reference is O(S^2 HD) per row). 4 same-seed rerun byte-identical.
# 5 step time at S512 b32 (16384 rows): (train_sec(70) - train_sec(20)) / 50, twice.
#   B48=.work/fl48 B512=.work/fl512 C=corpus.txt miniagi/latent/flash-gate.sh OUT
set -euo pipefail
fail() { echo "FAIL $1: $2"; exit 1; }
O=${1:?OUT}; H=$(cd "$(dirname "$0")" && pwd)
B48=${B48:?}; B512=${B512:?}; C=${C:?corpus}
mkdir -p "$O"
ARM=bytes EXTRA="corpus=$C seq=48" BIN=$B48 SELF=0 "$H/grad-gate.sh" "$O/b48" | tail -1
ARM=bytes EXTRA="corpus=$C seq=512" B=4 BIN=$B512 SELF=0 "$H/grad-gate.sh" "$O/b512" | tail -1
for r in 1 2; do mkdir -p "$O/det$r"; "$B512" bytes 3 32 7 "$O/det$r" 32 corpus="$C" seq=512 lr=1e-4 > "$O/det$r.log" 2>&1 || fail det "$r"; done
cmp -s "$O/det1/params.f32" "$O/det2/params.f32" && echo "PASS rerun byte-identical" || fail det "reruns differ"
sec() { "$B512" bytes "$1" 32 1 - 32 corpus="$C" seq=512 lr=1e-4 2>&1 | tee -a "$O/speed.log" | awk '/^RESULT/{for(i=1;i<=NF;i++) if($i=="train_sec") print $(i+1)}'; }
np=$(grep -m1 '^params' "$O/det1.log" | awk '{for(i=1;i<NF;i++) if($i=="np") print $(i+1)}')
for r in 1 2; do
  a=$(sec 20); z=$(sec 70); [ -n "$a" ] && [ -n "$z" ] || fail speed "see $O/speed.log"
  awk -v a="$a" -v z="$z" -v np="$np" 'BEGIN{ms=(z-a)*1000/50; rows=512*32; f6=6*np*rows; fa=f6+6*5*512*1024*rows;
    printf "S512 b32 ms/step %.2f rows/s %.0f MFU(6N) %.1f%% MFU(6N+attn) %.1f%%\n", ms, rows/(ms/1000), 100*f6/(ms/1000)/123e12, 100*fa/(ms/1000)/123e12}'
done
