#!/usr/bin/env bash
# Stub engine for the xfuse coordinator tests (serve/src/fuse.rs tests, bench/xfuse/x0-check.sh): speaks the
# serve/PROTOCOL.md wire with no model, including the xfuse additions (hidden_layer / hidden_file / hidden_from
# write a valid .bhid and print the `hid` line; embeds and embeds_pad are logged). Needs jq.
#   STUB_MODE   ok (default) | error (every request answers an error line) | nohid (ignores hidden_layer: no hid line)
#   STUB_LOG    one line per event
#   STUB_TMAX   ready-line tmax (default 16384)    STUB_KV  ready-line kv (default int8; "none" omits the key, as spark does)
#   STUB_IDS    token ids a request answers with (default "5 6 7 8 9 10 11 12"), cut at the request's n
#   STUB_H      n_embd of the .bhid rows (default 8)
#   STUB_GTT_FILE, STUB_GTT_BYTES  write the bytes into that file before the ready line (a fake mem_info_gtt_used)
#   STUB_SLEEP  seconds between tokens; a {"cancel":ID} line read in that gap ends the request (finish cancelled)
set -u
mode=${STUB_MODE:-ok}
log=${STUB_LOG:-/dev/null}
h=${STUB_H:-8}
read -r -a ids <<<"${STUB_IDS:-5 6 7 8 9 10 11 12}"
[ -n "${STUB_GTT_FILE:-}" ] && echo "${STUB_GTT_BYTES:-0}" >"$STUB_GTT_FILE"
kvpart=",\"kv\":\"${STUB_KV:-int8}\""
[ "${STUB_KV:-}" = none ] && kvpart=""
echo "{\"ready\":true,\"tmax\":${STUB_TMAX:-16384},\"mrows\":1,\"kmax\":0,\"spec_k\":0,\"pack\":\"stub\"$kvpart}"
echo "ready mode=$mode hid=${BARO_HID:-0} pack=${BARO_PACK:-}" >>"$log"
trap 'echo "stdin-eof" >>"$log"' EXIT
le32() { printf "$(printf '\\x%02x\\x%02x\\x%02x\\x%02x' $(($1 & 255)) $((($1 >> 8) & 255)) $((($1 >> 16) & 255)) $((($1 >> 24) & 255)))"; }
done_line() { echo "{\"id\":$1,\"done\":true,\"n\":$2,\"prefill_s\":0.0,\"decode_s\":0.0,\"tok_s\":1.0,\"finish\":\"$3\"}"; }
while IFS= read -r line; do
  case "$line" in *'"cancel":'*) echo "idle-cancel" >>"$log"; continue ;; esac
  id=$(jq -r '.id' <<<"$line")
  n=$(jq -r '.n' <<<"$line")
  plen=$(jq -r '.prompt | length' <<<"$line")
  hl=$(jq -r '.hidden_layer // empty' <<<"$line")
  hf=$(jq -r '.hidden_file // empty' <<<"$line")
  hfrom=$(jq -r '.hidden_from // 0' <<<"$line")
  echo "request $id n=$n plen=$plen hidden_layer=${hl:--} hidden_from=$hfrom embeds=$(jq -c '.embeds // []' <<<"$line") embeds_pad=$(jq -r '.embeds_pad // "-"' <<<"$line") spec=$(jq -r '.spec' <<<"$line")" >>"$log"
  echo "line $line" >>"$log"
  if [ "$mode" = error ]; then echo "{\"id\":$id,\"error\":\"boom\"}"; continue; fi
  if [ -n "$hl" ] && [ "${BARO_HID:-0}" != 1 ]; then echo "{\"id\":$id,\"error\":\"hidden_layer needs the engine started with BARO_HID=1\"}"; continue; fi
  cnt=${#ids[@]}; [ "$n" -lt "$cnt" ] && cnt=$n
  fin=length; sent=0
  for ((i = 0; i < cnt; i++)); do
    if [ -n "${STUB_SLEEP:-}" ] && read -t "$STUB_SLEEP" -r l && [[ $l == *'"cancel":'* ]]; then echo "cancel $id" >>"$log"; fin=cancelled; break; fi
    echo "{\"id\":$id,\"tok\":${ids[$i]}}"
    sent=$((sent + 1))
  done
  if [ -n "$hl" ] && [ "$mode" != nohid ] && [ "$fin" != cancelled ]; then
    rows=$((sent > 0 ? sent - 1 : 0))
    {
      printf 'BHID'; le32 1; le32 "$rows"; le32 "$h"; le32 "$hl"; le32 "$hfrom"; le32 "$hfrom"; le32 0
      for ((r = 0; r < rows; r++)); do le32 "${ids[$r]}"; done
      head -c $((4 * rows * h)) /dev/zero
    } >"$hf.tmp" && mv "$hf.tmp" "$hf"
    echo "{\"id\":$id,\"hid\":{\"rows\":$rows,\"layer\":$hl,\"file\":\"$hf\"}}"
    echo "hid $hf rows=$rows" >>"$log"
  fi
  done_line "$id" "$sent" "$fin"
done
