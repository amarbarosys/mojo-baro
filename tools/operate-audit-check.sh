#!/usr/bin/env bash
# operate-audit-check: the committed gate for docs/OPERATE-AUDIT.md. Builds tools/operate-audit.mojo, requires --check to PASS on the tree,
# then plants nine defects in copies and requires each to FAIL: a capability naming a setting that does not exist, an unknown status word,
# a flag naming a missing setting, a stale audit file, a stale skill reference, a citation of an untracked file, a setting removed from
# serve/web/settings-data.json (its "in GUI?" cell would read MISSING), a capability whose gui field names no tab, and a name the code
# reads that docs/settings.toml lacks. A gate that cannot fail is not a gate.
set -euo pipefail
cd "$(dirname "$0")/.."
MOJO=${MOJO:-./.venv/bin/mojo}; [ -x "$MOJO" ] || MOJO=mojo
mkdir -p .work
rm -f .work/operate-audit
timeout 300 "$MOJO" build tools/operate-audit.mojo -I . -o .work/operate-audit > .work/operate-audit-build.log 2>&1 || { echo "FAIL build: see .work/operate-audit-build.log"; exit 1; }
[ -x .work/operate-audit ] || { echo "FAIL build: no binary"; exit 1; }
.work/operate-audit --check || { echo "FAIL check: the tree is stale or inconsistent"; exit 1; }
sources_tracked() { # every file named in a `source` or `best` field of $1 is tracked by git (a public doc must not cite a private file)
  local f=$1 bad=0 p
  for p in $(grep -E '^(source|best|gui|check) = ' "$f" | grep -oE '[A-Za-z0-9_./-]+\.(md|mojo|rs|sh|toml|py|json)' | sort -u); do
    git ls-files --error-unmatch -- "$p" >/dev/null 2>&1 || { echo "untracked or missing: $p"; bad=1; }
  done
  return $bad
}
sources_tracked docs/operate-capabilities.toml || { echo "FAIL sources: a cited file is not tracked"; exit 1; }
T=.work/operate-audit-copy
rm -rf "$T"; mkdir -p "$T/docs" "$T/skills/mojo-baro-operate/references"
for d in serve kernels tools face embed cpu; do ln -s "$PWD/$d" "$T/$d"; done
cp docs/settings.toml docs/operate-capabilities.toml docs/OPERATE-AUDIT.md "$T/docs/"
cp skills/mojo-baro-operate/references/capabilities.md "$T/skills/mojo-baro-operate/references/"
plant() { # name, sed expr, file, expected text
  cp docs/settings.toml docs/operate-capabilities.toml docs/OPERATE-AUDIT.md "$T/docs/"
  sed -i "$2" "$T/$3"
  out=$(.work/operate-audit --root "$T" --check 2>&1 || true)
  grep -q "$4" <<<"$out" || { echo "FAIL falsifier $1: not caught (got: $out)"; exit 1; }
  echo "ok falsifier: $1"
}
plant "unknown setting in a capability" '0,/"BARO_SPEC_K"/s//"BARO_SPEC_K", "BARO_ZZ_NOPE"/' docs/operate-capabilities.toml 'names BARO_ZZ_NOPE'
plant "unknown status word" '0,/status = "WORKS"/s//status = "GREAT"/' docs/operate-capabilities.toml 'status GREAT'
plant "flag names a missing setting" '0,/setting = "BARO_PACK"/s//setting = "BARO_ZZ_NOPE"/' docs/operate-capabilities.toml 'names setting BARO_ZZ_NOPE'
plant "stale audit file" '$a extra line' docs/OPERATE-AUDIT.md 'FAIL stale'
plant "stale skill reference" '$a extra line' skills/mojo-baro-operate/references/capabilities.md 'FAIL stale'
cp docs/operate-capabilities.toml "$T/cap.toml"; sed -i '0,/^source = "/s//source = "CLAUDE.md; /' "$T/cap.toml"
if sources_tracked "$T/cap.toml" > /dev/null 2>&1; then echo "FAIL falsifier citing an untracked file: not caught"; exit 1; fi
echo "ok falsifier: a citation of an untracked file"
plant "capability gui names no tab" '0,/^gui = "yes (control): Chat request tab/s//gui = "yes (control): Nowhere tab/' docs/operate-capabilities.toml 'names no tab of tabs'
T2=.work/operate-audit-copy2 # a copy whose serve/ is real (the tracked files), so the JSON and a source file can change
rm -rf "$T2"; mkdir -p "$T2/docs" "$T2/skills/mojo-baro-operate/references"
git ls-files -z serve | tar --null -cf - -T - | tar -xf - -C "$T2"
for d in kernels tools face embed cpu; do ln -s "$PWD/$d" "$T2/$d"; done
cp docs/settings.toml docs/operate-capabilities.toml docs/OPERATE-AUDIT.md "$T2/docs/"
cp skills/mojo-baro-operate/references/capabilities.md "$T2/skills/mojo-baro-operate/references/"
sed -i '/^{"key":"BARO_TMAX"/d' "$T2/serve/web/settings-data.json"
out=$(.work/operate-audit --root "$T2" --check 2>&1 || true)
grep -q 'setting BARO_TMAX is not in serve/web/settings-data.json' <<<"$out" || { echo "FAIL falsifier a setting missing from the GUI data: not caught (got: $out)"; exit 1; }
echo "ok falsifier: a setting removed from serve/web/settings-data.json"
cp serve/web/settings-data.json "$T2/serve/web/settings-data.json"
nope=BARO_AAA_ZZ_NOPE # built from a variable: this script is itself scanned for names the code reads
echo 'var planted = getenv("'"$nope"'")' >> "$T2/serve/cert_hook.mojo"
out=$(.work/operate-audit --root "$T2" --check 2>&1 || true)
grep -q "first $nope" <<<"$out" || { echo "FAIL falsifier a name the code reads and the docs lack: not caught (got: $out)"; exit 1; }
echo "ok falsifier: a name the code reads that docs/settings.toml lacks"
rm -rf "$T" "$T2"
echo "PASS operate-audit-check"
