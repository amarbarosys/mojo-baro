#!/usr/bin/env bash
# baro pull NAME | REPO FILE [--yes] : get a GGUF from Hugging Face into $BARO_MODELS (default ~/Models)
# baro pull --list                   : the named models (docs/models.tsv: name, repo, file, note, sha256)
# Without --yes it prints the URL and the target and exits 2: nothing is fetched. With --yes it downloads to
# FILE.part, checks the sha256 Hugging Face publishes for the file (x-linked-etag), then renames.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
cat_f=$here/docs/models.tsv
dest_root=${BARO_MODELS:-$HOME/Models}
yes=0; args=()
for a in "$@"; do case $a in --yes) yes=1;; *) args+=("$a");; esac; done
set -- "${args[@]}"
if [ "${1:-}" = --list ] || [ $# = 0 ]; then
  echo "usage: baro pull NAME [--yes] | baro pull REPO FILE [--yes]"
  awk -F'\t' 'NR > 1 && $1 !~ /^#/ {printf "  %-24s %s/%s  %s\n", $1, $2, $3, $4}' "$cat_f"
  exit 0
fi
if [ $# = 1 ]; then
  row=$(awk -F'\t' -v n="$1" 'NR > 1 && $1 == n' "$cat_f")
  [ -n "$row" ] || { echo "FAIL pull: no model named $1 (baro pull --list), or pass REPO FILE" >&2; exit 1; }
  IFS=$'\t' read -r _ repo file _ pin <<<"$row"
else
  repo=$1; file=$2; pin=""
fi
case $file in *.gguf) ;; *) echo "FAIL pull: $file is not a .gguf" >&2; exit 1;; esac
url="https://huggingface.co/$repo/resolve/main/$file"
dest=$dest_root/${repo##*/}/$file
if [ -s "$dest" ]; then echo "present: $dest"; echo "next: tools/baro serve $dest"; exit 0; fi
# the same file under another folder name (a manual download): with a catalog sha256 it counts as present, nothing is fetched
if [ ${#pin} = 64 ]; then
  while IFS= read -r f; do
    [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$pin" ] && { echo "present: $f (sha256 matches the catalog)"; echo "next: tools/baro serve $f"; exit 0; }
  done < <(find "$dest_root" -maxdepth 3 -name "$file" -type f 2>/dev/null)
fi
if [ $yes = 0 ]; then
  echo "would fetch: $url"
  echo "        to: $dest"
  echo "rerun with --yes to download (check the model licence on https://huggingface.co/$repo first)"
  exit 2
fi
mkdir -p "$(dirname "$dest")"
hdr=$(curl -sIL --max-time 30 "$url") || { echo "FAIL pull: HEAD $url" >&2; exit 1; }
want=$(grep -i '^x-linked-etag:' <<<"$hdr" | tail -1 | tr -d '"\r' | awk '{print $2}')
# a catalog pin that Hugging Face no longer serves means the repo changed the file: stop before the download
[ ${#pin} != 64 ] || [ -z "$want" ] || [ "$want" = "$pin" ] || { echo "FAIL pull: Hugging Face now serves sha256 $want, catalog pins $pin; update docs/models.tsv" >&2; exit 1; }
[ -n "$want" ] || want=$pin
size=$(grep -i '^x-linked-size:' <<<"$hdr" | tail -1 | tr -d '\r' | awk '{print $2}')
[ -n "$size" ] && echo "size: $(( size / 1048576 )) MiB"
free=$(df -B1 --output=avail "$(dirname "$dest")" | tail -1)
[ -z "$size" ] || [ "$free" -gt "$size" ] || { echo "FAIL pull: $(( free / 1048576 )) MiB free at $(dirname "$dest"), need $(( size / 1048576 ))" >&2; exit 1; }
curl -fL --retry 3 -C - -o "$dest.part" "$url" || { echo "FAIL pull: download stopped; rerun to resume ($dest.part)" >&2; exit 1; }
if [ ${#want} = 64 ]; then
  got=$(sha256sum "$dest.part" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "FAIL pull: sha256 $got, Hugging Face says $want; kept $dest.part" >&2; exit 1; }
  echo "sha256: $got (matches Hugging Face)"
else
  echo "sha256: Hugging Face sent no LFS hash for this file; not checked"
fi
mv "$dest.part" "$dest"
echo "pulled: $dest"
echo "next: tools/baro serve $dest"
