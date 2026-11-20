#!/usr/bin/env bash
# train-tune: GPU clock/voltage tuner for the Metis trainer, scored by updates per joule (board power, hwmon
# power1_average at 5 Hz) with CPU package energy (RAPL, corewait's counter) beside it. Modelled on baro-miner
# tools/tune-coin.sh: knobs through /run/lactd.sock into the ACTIVE LACT profile (protocol ~/iTools/gpu/lact-offset),
# its clocks recorded first and written back on exit (NOT after a crash: knobs persist in the profile; restore by hand). Limits: mV >= -100 (-125 crashed this card), 1100 <= mclk <= 1250 (1000 hung it).
#   train-tune.sh OUT [UPD 250]   (queues itself: one gpu-wait job holds the card for every arm)
# Arms: core caps CORES at -100 mV, mclk 1250, forward then reverse order (drift control), then MCLKS at the best core.
# Gate per arm: the trainer's loss lines (same seed, same data) equal the first arm's byte for byte (a silent compute
# error at a low voltage changes them), and no amdgpu timeout/reset/fault in the kernel log. Every arm logs the measured
# sclk: a cap the card does not follow is not a result. OS note: ~/Brain/OS/2026-11-20-lact-metis-train-sweep.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=${1:?OUT}; UPD=${2:-250}
CORES=${CORES:-"2700 2500 2300 2200 2000 1800"}; MCLKS=${MCLKS:-"1100"}  # mclk 1000 at -100 mV hard-hung the box 2026-11-20 (arm 14); MV=${MV:--100}
if [ -z "${GPU_WAITING_ROOM_JOB:-}" ]; then
  mkdir -p "$O"
  exec gpu-wait run --vram 22 --mem 16 --timeout 1800 --label train-tune -- env CORES="$CORES" MCLKS="$MCLKS" MV="$MV" \
    bash "$PWD/miniagi/latent/train-tune.sh" "$O" "$UPD"
fi
HW=$(dirname "$(ls /sys/class/drm/card1/device/hwmon/hwmon*/power1_average | head -1)"); OD=$HW/../../pp_od_clk_voltage
RA=/sys/class/powercap/intel-rapl:0/energy_uj; RMAX=$(cat /sys/class/powercap/intel-rapl:0/max_energy_range_uj); SOCK=/run/lactd.sock ID=1002:744C-1DA2:471E-0000:03:00.0
B=.work/latent63m/q2048r
A="corpus=.work/m400.u16 vocab=.work/tokq/q.vocab lr=3e-4 warmup=30 cool=0.2 zinit=1 warm=20 seq=2048"
req() { printf "%s\n" "$1" | socat -t 5 - UNIX-CONNECT:$SOCK; }
set1() {  # type value: set + confirm (an unconfirmed set reverts after 5 s)
  local r; r=$(req "{\"command\":\"set_clocks_value\",\"args\":{\"id\":\"$ID\",\"command\":{\"type\":\"$1\",\"value\":$2}}}")
  case $r in *"\"status\":\"ok\""*) ;; *) echo "FAIL set $1=$2: $r"; return 1;; esac
  r=$(req "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}")
  case $r in *"\"status\":\"ok\""*) ;; *) echo "FAIL confirm $1=$2: $r"; return 1;; esac; }
od() { awk -v k="$1" "\$0~k{getline; getline; sub(/^[0-9]+: */,\"\"); gsub(/[^0-9-]/,\"\"); print; exit}" $OD; }
apply() { set1 max_core_clock $1 && set1 max_memory_clock $2 && set1 voltage_offset $3; }
C0=$(od OD_SCLK) M0=$(od OD_MCLK) V0=$(awk "/OD_VDDGFX_OFFSET/{getline; gsub(/[^0-9-]/,\"\"); print; exit}" $OD)
P0=$(lact cli profile get)
trap "apply $C0 $M0 $V0 >/dev/null || echo FAIL restore; echo \"restored $P0 core \$(od OD_SCLK) mclk \$(od OD_MCLK)\" >> $O/restore.txt" EXIT
echo "start $P0 core $C0 mclk $M0 mv $V0" | tee $O/start.txt
[ "$MV" -ge -100 ] || { echo "FAIL guard: $MV mV past -100"; exit 1; }
$B toks 40 8 1 - 8 $A > $O/warmup.log 2>&1 || { echo "FAIL warmup"; exit 1; }
printf 'k\tcore\tmclk\tmv\tms_per_update\tgpu_w\tsclk_mhz\ttemp_c\tgpu_j_per_update\tcpu_w\tcpu_j_per_update\tupdates_per_kj\tstatus\n' > $O/arms.tsv
k=0; REF=""
trial() {  # core mclk mv
  k=$((k + 1)); local st=ok since; since=$(date "+%F %T")
  apply "$@" >&2 || st=setfail; sleep 3
  ( while :; do echo "$(date +%s.%N | cut -c1-14) $(cat $HW/power1_average) $(cat $HW/freq1_input) $(cat $HW/temp1_input) $(cat $RA)"; sleep 0.2; done ) > $O/pw-$k.txt & local sp=$!
  local t0; t0=$(date +%s.%N)
  [ $st = ok ] && { $B toks $UPD 8 1 - 8 $A > $O/run-$k.log 2>&1 || st=runfail; }
  local t1; t1=$(date +%s.%N); kill $sp; wait $sp 2>/dev/null || true
  journalctl -k --since "$since" --no-pager | grep -qiE "amdgpu.*(timeout|reset|fault|error)" && st=gpufault
  local loss; loss=$(grep -E '^toks it' $O/run-$k.log | sha256sum | cut -c1-16)
  [ -z "$REF" ] && REF=$loss; [ $st = ok ] && [ "$loss" != "$REF" ] && st=lossdiff
  local ms; ms=$(awk '/^STEADY/{print $3}' $O/run-$k.log)
  awk -v a="$t0" -v b="$t1" -v ms="${ms:-0}" -v k=$k -v c=$1 -v m=$2 -v v=$3 -v st=$st -v rmax=$RMAX '
    $1 >= a + 12 && $1 <= b - 4 { n++; w += $2/1e6; f += $3/1e6; t += $4/1000; if (!s0) { s0 = $1 } else { d = $5 - pe; if (d < 0) d += rmax; ej += d } pe = $5; s1 = $1 }
    END { cw = (s1 > s0) ? ej / 1e6 / (s1 - s0) : 0;  # wrap-safe: RAPL wraps at max_energy_range_uj gw = n ? w/n : 0
      printf "%d\t%d\t%d\t%d\t%.2f\t%.1f\t%d\t%.1f\t%.2f\t%.1f\t%.2f\t%.1f\t%s\n", k, c, m, v, ms, gw, (n ? f/n : 0), (n ? t/n : 0),
        gw*ms/1000, cw, cw*ms/1000, (ms > 0 ? 1e6/(gw*ms) : 0), st }' $O/pw-$k.txt | tee -a $O/arms.tsv
  [ $st = gpufault ] && { echo "FAIL gpu fault at core $1 mclk $2 mv $3, stopping"; exit 1; }
  return 0; }
for c in $CORES; do trial $c 1250 $MV; done
for c in $(echo $CORES | tr ' ' '\n' | tac); do trial $c 1250 $MV; done
best=$(awk -F'\t' 'NR > 1 && $13 == "ok" {s[$2] += $12; n[$2]++} END {for (c in s) print s[c]/n[c], c}' $O/arms.tsv | sort -rn | head -1 | cut -d' ' -f2)
for m in $MCLKS; do trial $best $m $MV; done
echo "BEST core $best (mean updates/kJ over both passes); arms in $O/arms.tsv"
