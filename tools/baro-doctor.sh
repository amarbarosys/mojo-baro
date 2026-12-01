#!/usr/bin/env bash
# baro doctor: check what `baro serve` needs on this machine; every FAIL line carries the one command that fixes it.
#   tools/baro doctor [--json]      exit 0 all PASS (WARN allowed), 1 any FAIL
set -uo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
json=0; [ "${1:-}" = --json ] && json=1
fails=0; rows=()
row() { # STATE NAME DETAIL [FIX]
  rows+=("$1|$2|$3|${4:-}")
  [ "$1" = FAIL ] && fails=$((fails + 1))
  return 0
}
have() { command -v "$1" >/dev/null 2>&1; }
PATH=$PATH:$HOME/.cargo/bin:$HOME/.local/bin:/opt/rocm/bin  # default install dirs that a login PATH may miss

# GPU and driver
if [ -e /dev/kfd ]; then
  if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then row PASS kfd "/dev/kfd readable and writable"
  else row FAIL kfd "/dev/kfd not accessible by $(id -un)" "sudo usermod -aG render,video $(id -un) && log out and in"; fi
else row FAIL kfd "/dev/kfd missing: amdgpu kernel driver not loaded" "install ROCm 7.2 (https://rocm.docs.amd.com) and reboot"; fi
rocm=$(cat /opt/rocm/.info/version 2>/dev/null || true)
if [ -n "$rocm" ]; then
  if [ "${rocm%%.*}" -ge 7 ] 2>/dev/null; then row PASS rocm "ROCm $rocm"; else row WARN rocm "ROCm $rocm (needs 7.2 or newer)" "upgrade ROCm (https://rocm.docs.amd.com)"; fi
else row FAIL rocm "no /opt/rocm/.info/version" "install ROCm 7.2 (https://rocm.docs.amd.com)"; fi
# gfx id from the kfd topology (gfx_target_version 110000 = gfx1100): no rocminfo on PATH needed
gfx=""
for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  v=$(awk '$1 == "gfx_target_version" {print $2}' "$p" 2>/dev/null)
  [ -n "$v" ] && [ "$v" != 0 ] || continue
  gfx=$(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100))); break
done
case $gfx in
  gfx1100) row PASS gpu "$gfx (RX 7900 XTX/XT class, the tuned target)";;
  gfx110[1-3]) row WARN gpu "$gfx (RDNA3, builds; tuning unmeasured)" "BARO_TARGET_ACCELERATOR=$gfx tools/baro serve ...; report numbers: docs/amd-family.md";;
  gfx120[01]) row WARN gpu "$gfx (RDNA4, self-test only)" "bench/rdna4-selftest.sh";;
  "") row FAIL gpu "no AMD GPU in /sys/class/kfd/kfd/topology" "check: /opt/rocm/bin/rocminfo | grep gfx; CPU backend: GUIDE.md#other-backends-cpu-nvidia-rdna4-phone";;
  *) row WARN gpu "$gfx (not RDNA3/4, unsupported)" "CPU backend: GUIDE.md#other-backends-cpu-nvidia-rdna4-phone";;
esac
vt=0; vu=0
for d in /sys/class/drm/card*/device; do
  [ -r "$d/mem_info_vram_total" ] || continue
  t=$(cat "$d/mem_info_vram_total"); [ "$t" -gt "$vt" ] || continue
  vt=$t; vu=$(cat "$d/mem_info_vram_used")
done
if [ "$vt" -gt 0 ]; then
  free_gb=$(( (vt - vu) / 1073741824 ))
  if [ "$free_gb" -ge 8 ]; then row PASS vram "$free_gb GB free of $((vt / 1073741824)) GB"
  else row WARN vram "$free_gb GB free of $((vt / 1073741824)) GB" "close GPU apps, or serve with --mode low-vram"; fi
else row WARN vram "cannot read mem_info_vram_total" ""; fi

# toolchain
if [ -x "$here/.venv/bin/mojo" ]; then mv_=$("$here/.venv/bin/mojo" --version 2>/dev/null || true); row PASS mojo "${mv_%%$'\n'*}"
else row FAIL mojo "no $here/.venv/bin/mojo" "cd $here && uv sync"; fi
have uv || [ -x "$here/.venv/bin/mojo" ] || row FAIL uv "uv not on PATH" "curl -LsSf https://astral.sh/uv/install.sh | sh"
if [ -x "$here/serve/target/release/baro-serve" ]; then row PASS front "serve/target/release/baro-serve built"
elif have cargo; then row WARN front "baro-serve not built yet (first serve builds it)" "cd $here/serve && cargo build --release"
else row FAIL front "baro-serve not built and no cargo" "curl https://sh.rustup.rs -sSf | sh"; fi
for t in jq curl git; do
  if have $t; then row PASS $t "$(command -v $t)"; else row FAIL $t "$t not on PATH" "install $t with your package manager"; fi
done

# disk and RAM
cache=${BARO_CACHE:-$HOME/.cache/baro}; mkdir -p "$cache" 2>/dev/null || true
dfree=$(df -BG --output=avail "$cache" 2>/dev/null | tail -1 | tr -dc 0-9)
if [ "${dfree:-0}" -ge 30 ]; then row PASS disk "${dfree} GB free at $cache"
else row WARN disk "${dfree:-?} GB free at $cache (a 9B model needs about 15 GB of engine + pack)" "BARO_CACHE=/bigger/disk"; fi
ram=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
if [ "$ram" -ge 30 ]; then row PASS ram "$ram GB"; else row WARN ram "$ram GB (9B models want 32 GB)" ""; fi

if [ $json = 1 ]; then
  printf '%s\n' "${rows[@]}" | jq -R 'split("|") | {state: .[0], check: .[1], detail: .[2], fix: .[3]}' | jq -s .
else
  for r in "${rows[@]}"; do
    IFS='|' read -r s n d f <<<"$r"
    printf '%-4s %-6s %s\n' "$s" "$n" "$d"
    [ -z "$f" ] || [ "$s" = PASS ] || printf '            fix: %s\n' "$f"
  done
  if [ $fails = 0 ]; then echo "doctor: ready (next: tools/baro serve MODEL.gguf)"; else echo "doctor: $fails FAIL"; fi
fi
[ $fails = 0 ]
