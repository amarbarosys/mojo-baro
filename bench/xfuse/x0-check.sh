#!/usr/bin/env bash
# x0-check.sh: the X0 gate of docs/design/xfuse.md (the fuse coordinator in baro-serve).
#   bash bench/xfuse/x0-check.sh [cpu|gpu|all]        default all; stages print PASS or FAIL <step>: <reason>
# cpu: stub engines and a stub bridge (serve/src/bin/stub_engine.sh, stub_xbridge.sh; needs jq and curl). Text channel,
#      latent plumbing (hid line, spans, bridge apply, embeds with the pad run), the 409 and 503 refusals, and the
#      readers: without --fuse-dir /v1/models and one chat response are byte-identical to the binary built from the
#      base commit (X0_BASE_BIN, default .work/xfuse/t1/base-target/release/baro-serve; built by
#      `git archive e607b7b serve` + `cargo build --release`).
# gpu: real engines (profiles/fuse) under one gpu-wait job. First the shipped pair qwen-llama (Ornith-1.5-9B + Llama-3.1-8B):
#      its engines need 25320 MiB at 16K (measured), so the load must answer 503 fuse_vram_insufficient with the real
#      numbers (or 200 on a card that fits it; either is recorded). Then the pair that runs, qwen-llama1b (Ornith +
#      Llama-3.2-1B): baro-serve --fuse-only prints ready, /v1/models lists fuse:qwen-llama1b, a streamed GSM8K-style chat with
#      max_tokens 16000 returns member chunks then speaker text, the last chunk's fuse block shows tmax >= 16384 and
#      vram_mb > 0 (read from fdinfo) for both engines, and /v1/fuse/status agrees with sysfs.
# Knobs: X0_BIN (default serve/target/release/baro-serve), X0_WORK (default .work/xfuse/t1/x0check),
#        X0_RECEIPTS (default exchange/receipts/xfuse/t1).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
BIN=${X0_BIN:-$ROOT/serve/target/release/baro-serve}
BASE=${X0_BASE_BIN:-$ROOT/.work/xfuse/t1/base-target/release/baro-serve}
W=${X0_WORK:-$ROOT/.work/xfuse/t1/x0check}
REC=${X0_RECEIPTS:-$ROOT/exchange/receipts/xfuse/t1}
STUB=$ROOT/serve/src/bin
STAGE=${1:-all}
SERVER=""

fail() { echo "FAIL $1: $2"; exit 1; }
ok() { echo "PASS $1: $2"; }
need() { command -v "$1" > /dev/null 2>&1 || fail tools "$1 is not installed"; }
cleanup() { [ -z "$SERVER" ] || { kill "$SERVER" 2> /dev/null || true; wait "$SERVER" 2> /dev/null || true; }; }
trap cleanup EXIT

# start_server TAG ENVFILE_OR_EMPTY ARGS... : starts $BIN, waits for "ready", sets PORT and BASEURL
start_server() {
  local tag=$1; shift
  local bin=$1; shift
  : > "$W/$tag.out"
  "$bin" "$@" --port 0 > "$W/$tag.out" 2> "$W/$tag.err" &
  SERVER=$!
  local i
  for i in $(seq 1 600); do
    if [[ "$(cat "$W/$tag.out")" == *ready* ]]; then break; fi
    kill -0 "$SERVER" 2> /dev/null || fail "$tag-start" "server exited: $(tail -2 "$W/$tag.err")"
    sleep 0.1
  done
  [[ "$(cat "$W/$tag.out")" == *ready* ]] || fail "$tag-start" "no ready line in 60 s: $(tail -2 "$W/$tag.err")"
  PORT=$(sed -n 's#^listening on http://[^:]*:\([0-9]*\)$#\1#p' "$W/$tag.out" | head -1)
  [ -n "$PORT" ] || fail "$tag-start" "no port in: $(cat "$W/$tag.out")"
  BASEURL=http://127.0.0.1:$PORT
}

stop_server() { cleanup; SERVER=""; }

# call METHOD PATH [JSON] : body in $W/resp.json, status in $CODE
call() {
  local m=$1 p=$2 b=${3:-}
  if [ -n "$b" ]; then
    CODE=$(curl -s -o "$W/resp.json" -w '%{http_code}' -X "$m" -H 'content-type: application/json' --data "$b" "$BASEURL$p")
  else
    CODE=$(curl -s -o "$W/resp.json" -w '%{http_code}' -X "$m" "$BASEURL$p")
  fi
}

expect() { # expect STEP WANT_CODE JQ_FILTER : status and a jq -e filter over resp.json
  [ "$CODE" = "$2" ] || fail "$1" "status $CODE, wanted $2: $(head -c 300 "$W/resp.json")"
  jq -e "$3" "$W/resp.json" > /dev/null || fail "$1" "filter $3 is false on: $(head -c 400 "$W/resp.json")"
}

events() { jq -R 'select(startswith("data: ")) | .[6:] | select(. != "[DONE]") | fromjson' "$1" | jq -s '.'; }

mini_tokenizer() { # id 63 is the special <pad> of the stub speaker
  jq -n '{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":63,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":((reduce range(0;63) as $i ({}; .["w\($i)"]=$i)) + {"<pad>":63,"[UNK]":64}),"unk_token":"[UNK]"}}' > "$1"
}

stub_member() { # stub_member ID PAD KIND VRAM
  cat > "$W/fuse/members/$1.toml" << EOF
[member]
id = "$1"
name = "Stub $1"
family = "llama"
engine_kind = "$3"
engine = "$STUB/stub_engine.sh"
pack = "$W/pack"
hidden = 8
layers = 32
vocab = 65
think = "none"
soft_pad_id = $2
vram_gb = $4
[env]
STUB_H = "8"
STUB_LOG = "$W/$1.log"
EOF
}

stage_cpu() {
  need jq; need curl
  [ -x "$BIN" ] || fail cpu-build "$BIN is missing: cargo build --release --bin baro-serve in serve/"
  rm -rf "$W"; mkdir -p "$W/fuse/members" "$W/pack" "$W/run" "$W/user"
  mini_tokenizer "$W/pack/tokenizer.json"
  stub_member s-spk 63 engine 0.5
  stub_member s-m1 -1 spark 0.5
  stub_member s-big -1 spark 9999
  printf 'baro-xbridge v1 step=1 hm=8 hs=8 layer=30 np=1\nbinary\n' > "$W/b.xbr"
  printf '[fuse]\nname = "stub-text"\nspeaker = "s-spk"\nchannel = "text"\n[[member]]\nid = "s-m1"\n' > "$W/fuse/stub-text.toml"
  printf '[fuse]\nname = "stub-both"\nspeaker = "s-spk"\nchannel = "both"\n[[member]]\nid = "s-m1"\nhidden_layer = 30\nbridge = "%s"\n' "$W/b.xbr" > "$W/fuse/stub-both.toml"
  printf '[fuse]\nname = "stub-nobridge"\nspeaker = "s-spk"\nchannel = "latent"\n[[member]]\nid = "s-m1"\n' > "$W/fuse/stub-nobridge.toml"
  printf '[fuse]\nname = "stub-big"\nspeaker = "s-spk"\nchannel = "text"\n[[member]]\nid = "s-big"\n' > "$W/fuse/stub-big.toml"
  local msg='{"model":"fuse:stub-text","messages":[{"role":"user","content":"w1 w2 w3"}],"max_tokens":16000'

  # readers: without --fuse-dir the answers equal the base commit's (volatile telemetry fields added since the base are stripped)
  if [ ! -x "$BASE" ]; then fail cpu-base "base binary $BASE is missing: git archive e607b7b serve | tar -x -C DIR; cargo build --release there"; fi
  local plain='{"model":"x","messages":[{"role":"user","content":"w1 w2 w3"}],"max_tokens":16'
  for who in new base; do
    local bin=$BIN; [ "$who" = base ] && bin=$BASE
    start_server "plain-$who" "$bin" --engine "$STUB/stub_engine.sh" --pack "$W/pack"
    curl -s "$BASEURL/v1/models" > "$W/models-$who.json"
    curl -s -H 'content-type: application/json' --data "$plain}" "$BASEURL/v1/chat/completions" | jq -S 'del(.created, .usage.prompt_tokens_details, .timings.cpu_energy_j, .timings.energy_j, .timings.energy_shared, .timings.energy_src, .timings.j_per_token, .timings.watts_avg)' > "$W/chat-$who.json"
    stop_server
  done
  cmp -s "$W/models-new.json" "$W/models-base.json" || fail cpu-readers "/v1/models differs from the base binary: $(cat "$W/models-new.json") vs $(cat "$W/models-base.json")"
  cmp -s "$W/chat-new.json" "$W/chat-base.json" || fail cpu-readers "a chat response differs from the base binary"
  jq -e '.choices[0].message.content | length > 0' "$W/chat-new.json" > /dev/null || fail cpu-readers "the plain chat answered no content"
  ok cpu-readers "without --fuse-dir /v1/models ($(wc -c < "$W/models-new.json") bytes) and one chat response equal the base binary's"

  BARO_FUSE_USER_DIR=$W/user BARO_FUSE_RUN_DIR=$W/run BARO_XBRIDGE=$STUB/stub_xbridge.sh \
    start_server fuse "$BIN" --fuse-only --fuse-dir "$W/fuse"
  call GET /v1/models
  expect cpu-models 200 '[.data[].id] | index("fuse:stub-text") != null and index("fuse:stub-both") != null'
  call GET /v1/fuse/members
  expect cpu-members 200 '[.data[] | select(.available)] | length == 3'
  call GET /v1/fuse/presets
  expect cpu-presets 200 '.loaded == null and ([.data[] | .badge] | all(. == "unmeasured"))'
  ok cpu-routes "models, members, presets answer"

  # text channel, streamed: member activity first (empty choices), then the speaker, then the fuse block
  curl -sN -H 'content-type: application/json' --data "$msg,\"stream\":true}" "$BASEURL/v1/chat/completions" > "$W/text.sse"
  events "$W/text.sse" > "$W/text.events.json"
  jq -e '(map(select(.choices | length > 0)) | length) > 0' "$W/text.events.json" > /dev/null || fail cpu-text "no speaker chunk"
  jq -e '(map(select(.choices | length > 0)) | first) as $f | (index($f)) as $i | (.[:$i] | length > 0 and all(.fuse.member == "s-m1" and (.choices | length == 0)))' "$W/text.events.json" > /dev/null \
    || fail cpu-text "member chunks do not come first with empty choices"
  jq -e '[.[] | select(.fuse.member != null) | .fuse.phase] | .[0] == "start" and .[-1] == "done" and index("answer") != null' "$W/text.events.json" > /dev/null || fail cpu-text "member phases are not start, answer, done"
  jq -e '.[-1] | .choices[0].finish_reason != null and .fuse.arm == "text" and .fuse.members[0].tmax >= 16384 and .fuse.speaker.tmax >= 16384 and .fuse.members[0].id == "s-m1"' "$W/text.events.json" > /dev/null || fail cpu-text "last chunk fuse block: $(jq -c '.[-1].fuse' "$W/text.events.json")"
  call POST /v1/chat/completions "$msg}"
  expect cpu-text 200 '.fuse.members[0].text | length > 0'
  ok cpu-text "stream and non-stream: member chunks, speaker chunks, fuse block (tmax >= 16384 both)"

  # latent plumbing: hid line, spans, stub bridge apply, embeds with the pad run, keep
  call POST /v1/fuse/load '{"preset":"stub-both"}'
  expect cpu-load 200 '.loaded == "stub-both" and (.engines | length == 2)'
  call POST /v1/chat/completions "$(jq -c '.model = "fuse:stub-both" | .fuse = {"keep": true}' <<< "$msg}")"
  expect cpu-latent 200 '.fuse.arm == "both" and .fuse.members[0].hid_rows > 0 and .fuse.members[0].soft_rows > 0 and .fuse.members[0].bridge_sha != "" and (.fuse.members[0].files | length == 3)'
  local bhid bemb spans
  bhid=$(jq -r '.fuse.members[0].files.bhid' "$W/resp.json"); bemb=$(jq -r '.fuse.members[0].files.bemb' "$W/resp.json"); spans=$(jq -r '.fuse.members[0].files.spans' "$W/resp.json")
  [ -s "$bhid" ] && [ -s "$bemb" ] && [ -s "$spans" ] || fail cpu-latent "keep left no files"
  [ "$(head -c 4 "$bemb")" = BEMB ] && [ "$(head -c 4 "$bhid")" = BHID ] || fail cpu-latent "bad magic in the kept files"
  [[ "$(cat "$W/s-spk.log")" == *"embeds=[\"$bemb\"]"* ]] || fail cpu-latent "the speaker request line did not carry the .bemb: $(grep '^request' "$W/s-spk.log" | tail -1)"
  [[ "$(cat "$W/s-m1.log")" == *"hid=1"* ]] || fail cpu-latent "the member engine did not start with BARO_HID=1"
  call POST /v1/chat/completions "$(jq -c '.model = "fuse:stub-both"' <<< "$msg}")"
  expect cpu-latent 200 '.fuse.members[0].soft_rows > 0'
  ok cpu-latent "hid line, spans, bridge apply, embeds on the speaker line, BARO_HID on the member, keep files"

  # refusals
  call PUT /v1/fuse/presets/stub-text '{"speaker":"s-spk","channel":"text","members":[{"id":"s-m1"}]}'
  expect cpu-409 409 '.error.type == "fuse_preset_readonly"'
  call PUT /v1/fuse/presets/mine '{"speaker":"s-spk","channel":"text","members":[{"id":"s-m1"}],"measured":{"arm_sha":"x","date":"d","commit":"c","receipt":"r","n":1,"verdict":"beats_text"}}'
  expect cpu-400 400 '.error.type == "fuse_measured_not_writable"'
  [ ! -e "$W/user/mine.toml" ] || fail cpu-400 "a refused save wrote a file"
  call POST /v1/fuse/load '{"preset":"stub-nobridge"}'
  expect cpu-409 409 '.error.type == "fuse_bridge_missing"'
  call POST /v1/fuse/load '{"preset":"stub-big"}'
  expect cpu-503 503 '.error.type == "fuse_vram_insufficient" and .error.need_mb == 10238976 and .error.free_mb > 0'
  call POST /v1/chat/completions "$(jq -c '.fuse = {"arm":"loud"}' <<< "$msg}")"
  [ "$CODE" = 400 ] || fail cpu-400 "a bad arm answered $CODE"
  ok cpu-refusals "409 readonly + bridge_missing, 400 measured + bad arm, 503 vram_insufficient"
  stop_server
  ok cpu "stub stage"
}

stage_gpu() {
  need jq; need curl
  [ -x "$BIN" ] || fail gpu-build "$BIN is missing"
  command -v gpu-wait > /dev/null 2>&1 || fail gpu-tools "gpu-wait is not installed"
  mkdir -p "$W/gpu" "$REC"
  # gpu-wait carries neither env nor stdin: everything the inner stage reads goes inside the queued command
  gpu-wait run --shared --vram 19 --mem 24 --timeout 1500 --priority "${X0_PRIORITY:-0}" --label x0-check-gpu -- \
    bash -c "cd $ROOT && env X0_BIN=$BIN X0_WORK=$W X0_RECEIPTS=$REC bash bench/xfuse/x0-check.sh gpu-inner" || fail gpu "the gpu-wait job failed (see $W/gpu/)"
  ok gpu "real pair stage"
}

stage_gpu_inner() {
  need jq; need curl
  [ -x "$BIN" ] || fail gpu-build "$BIN is missing"
  mkdir -p "$W/gpu" "$REC"
  exec > >(tee "$W/gpu/inner.log") 2>&1
  local run=$W/gpu/run; rm -rf "$run"; mkdir -p "$run"
  BARO_FUSE_USER_DIR=$W/gpu/user BARO_FUSE_RUN_DIR=$run start_server gpu "$BIN" --fuse-only --fuse-dir "$ROOT/profiles/fuse"
  ok gpu-ready "baro-serve --fuse-only printed ready on port $PORT"
  call GET /v1/models
  expect gpu-models 200 '[.data[].id] | index("fuse:qwen-llama1b") != null'
  call GET /v1/fuse/members
  expect gpu-members 200 '[.data[] | select(.id == "ornith15-9b" or .id == "llama32-1b") | .available] | length == 2 and all'
  call POST /v1/fuse/load '{"preset":"qwen-llama"}'
  if [ "$CODE" = 503 ]; then
    expect gpu-pair8b 503 '.error.type == "fuse_vram_insufficient" and .error.member == "llama31-8b" and (.error.need_mb + 1024 > .error.free_mb)'
    cp "$W/resp.json" "$REC/x0-gpu-pair8b-refusal.json"
    ok gpu-pair8b "qwen-llama refused at load, as measured: $(jq -c '.error | {need_mb, free_mb, member}' "$W/resp.json")"
  else
    expect gpu-pair8b 200 '.loaded == "qwen-llama" and (.engines | length == 2) and all(.engines[]; .tmax >= 16384 and .vram_mb > 0)'
    cp "$W/resp.json" "$REC/x0-gpu-pair8b-status.json"
    ok gpu-pair8b "qwen-llama loaded on this card: $(jq -c '[.engines[] | {member, vram_mb}]' "$W/resp.json")"
  fi
  local q='Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Think it through and give the final number.'
  local body
  body=$(jq -nc --arg q "$q" '{model:"fuse:qwen-llama1b",stream:true,max_tokens:16000,messages:[{role:"user",content:$q}]}')
  curl -sN -H 'content-type: application/json' --data "$body" "$BASEURL/v1/chat/completions" > "$W/gpu/chat.sse" || fail gpu-chat "curl failed: $(tail -3 "$W/gpu.err")"
  events "$W/gpu/chat.sse" > "$W/gpu/events.json"
  jq -e '[.[] | select(.error != null)] | length == 0' "$W/gpu/events.json" > /dev/null || fail gpu-chat "an error event: $(jq -c '[.[] | select(.error != null)] | .[0]' "$W/gpu/events.json")"
  jq -e '[.[] | select(.fuse.member == "llama32-1b") | .fuse.phase] | .[0] == "start" and .[-1] == "done" and (index("answer") != null or index("think") != null)' "$W/gpu/events.json" > /dev/null || fail gpu-chat "no llama32-1b member chunks with a think or answer phase"
  jq -e '[.[] | select((.choices | length) > 0 and (.choices[0].delta.content // "" | length) > 0)] | length > 0' "$W/gpu/events.json" > /dev/null || fail gpu-chat "no speaker text"
  jq -e '(map(select(.choices | length > 0)) | first) as $f | (index($f)) as $i | (.[:$i] | length > 0 and all(.fuse.member == "llama32-1b"))' "$W/gpu/events.json" > /dev/null || fail gpu-chat "member chunks do not precede the speaker's"
  jq -e '.[-1] | .choices[0].finish_reason != null and .fuse.members[0].id == "llama32-1b" and .fuse.members[0].tmax >= 16384 and .fuse.speaker.id == "ornith15-9b" and .fuse.speaker.tmax >= 16384' "$W/gpu/events.json" > /dev/null || fail gpu-chat "last chunk fuse block: $(jq -c '.[-1].fuse' "$W/gpu/events.json")"
  jq -e '.[-1] | .fuse.members[0].vram_mb > 0 and .fuse.speaker.vram_mb > 0' "$W/gpu/events.json" > /dev/null || fail gpu-vram "vram_mb is not > 0 from fdinfo: $(jq -c '.[-1].fuse' "$W/gpu/events.json")"
  jq -e '(.[-1].fuse.members[0].tokens > 0) and (.[-1].fuse.speaker.tokens > 0)' "$W/gpu/events.json" > /dev/null || fail gpu-chat "a role produced no tokens"
  jq -e '.[-1].timings.fail == null or .[-1].timings.fail == 0' "$W/gpu/events.json" > /dev/null || fail gpu-chat "speaker fail word set"
  jq -c '{fuse: .[-1].fuse, usage: .[-1].usage, finish: .[-1].choices[0].finish_reason}' "$W/gpu/events.json" > "$REC/x0-gpu-last-chunk.json"
  jq -r '[.[] | select(.choices | length > 0) | .choices[0].delta.content // ""] | join("") | .[0:600]' "$W/gpu/events.json" > "$REC/x0-gpu-speaker-head.txt"
  jq -r '[.[] | select(.fuse.member == "llama32-1b" and (.fuse.delta != null)) | .fuse.delta] | join("") | .[0:600]' "$W/gpu/events.json" > "$REC/x0-gpu-member-head.txt"
  ok gpu-chat "member chunks, then speaker text; tmax >= 16384 and vram_mb > 0 for both engines (last chunk)"
  call GET /v1/fuse/status
  cp "$W/resp.json" "$REC/x0-gpu-status.json"
  expect gpu-status 200 '.loaded == "qwen-llama1b" and (.engines | length == 2) and all(.engines[]; .tmax >= 16384 and .vram_mb > 0 and .state == "idle")'
  # The card is shared with other jobs: sysfs is read before and after the status call, and the status value must
  # fall between the two (within 64 MiB), not equal one later read.
  local card sys0 sys1 lo hi status_used sum
  card=$(for c in /sys/class/drm/card[0-9]*; do if [ -r "$c/device/mem_info_vram_total" ]; then echo "$(cat "$c/device/mem_info_vram_total") $c"; fi; done | sort -n | tail -1 | cut -d' ' -f2)
  sys0=$(( $(cat "$card/device/mem_info_vram_used") / 1048576 ))
  call GET /v1/fuse/status
  sys1=$(( $(cat "$card/device/mem_info_vram_used") / 1048576 ))
  cp "$W/resp.json" "$REC/x0-gpu-status.json"
  lo=$sys0; hi=$sys1; [ "$lo" -gt "$hi" ] && { lo=$sys1; hi=$sys0; }
  status_used=$(jq '.vram.used_mb' "$W/resp.json")
  { [ "$status_used" -ge $(( lo - 64 )) ] && [ "$status_used" -le $(( hi + 64 )) ]; } || fail gpu-status "status used_mb $status_used is outside the sysfs readings $sys0 .. $sys1 MiB"
  sum=$(jq '[.engines[].vram_mb] | add' "$W/resp.json")
  [ "$sum" -le "$hi" ] || fail gpu-status "engine vram_mb sum $sum exceeds the card's used $hi MiB"
  ok gpu-status "status vram.used_mb $status_used within sysfs $sys0 .. $sys1 MiB, engines hold $sum MiB, gtt $(jq '.engines[0].gtt_mb' "$W/resp.json") MiB"
  call POST /v1/chat/completions "$(jq -c '.stream = false' <<< "$body")"
  expect gpu-chat 200 '.fuse.members[0].text | length > 0'
  jq -c '{fuse: .fuse | del(.members[0].text, .members[0].think), usage: .usage}' "$W/resp.json" > "$REC/x0-gpu-nonstream.json"
  ok gpu-nonstream "non-streaming response carries the member text and the same fuse block"
  call POST /v1/fuse/unload
  expect gpu-unload 200 '.loaded == null and (.engines | length == 0)'
  stop_server
  ok gpu-inner "all gpu checks"
}

mkdir -p "$W"
case $STAGE in
  cpu) stage_cpu ;;
  gpu) stage_gpu ;;
  gpu-inner) stage_gpu_inner ;;
  all) stage_cpu; stage_gpu ;;
  *) fail usage "stage $STAGE is not cpu, gpu or all" ;;
esac
echo "PASS x0-check ($STAGE)"
