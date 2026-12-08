#!/usr/bin/env bash
# toolgen: real read-only tool calls -> step-by-step tool rows for `cotfmt toolj` (question, think, tool call, the real
# result from metis-tools.sh, answer taken from that result). Every row's call ran; rows whose call errored or whose result
# does not hold the answer are dropped. Subjects with cksum % 10 == 0 go to heldout.jsonl (the tool-use gate), never train.
#   toolgen.sh OUT_DIR KIND [N]     KIND = js | brain | web | calc   (N subjects: js 600, brain 500, web 150, calc 800)
# web runs in a throwaway cdp-headless browser, never the user's.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
O=${1:?OUT_DIR}; K=${2:?KIND}; mkdir -p "$O"
T=$H/metis-tools.sh
rnd() { shuf --random-source=<(yes) "$@"; }
held() { [ $(( $(printf '%s' "$1" | cksum | cut -d' ' -f1) % 10 )) -eq 0 ]; }
# emit SUBJECT SPEC_JSON RESULT FINISH_JQ: FINISH_JQ maps {spec, r} to {think, answer} or empty; two question phrasings per call
emit() {
  local f; f=$(jq -c --arg r "$3" "{spec: ., r: \$r} | $4" <<< "$2") || return 0
  [ -n "$f" ] || return 0
  local dst=$O/$K.train.jsonl; held "$1" && dst=$O/$K.heldout.jsonl
  jq -c --argjson f "$f" --arg r "$3" '.qs[] as $q | {q: $q, steps: [{think: .think, name: .name, key: .key, val: .val, result: $r}],
     think: $f.think, answer: $f.answer}' <<< "$2" >> "$dst"
}
call() { "$T" "$(jq -r .name <<< "$1")" "$(jq -c '{(.key): .val}' <<< "$1")" 2>/dev/null || true; }
: > "$O/$K.train.jsonl"; : > "$O/$K.heldout.jsonl"

case "$K" in
js)
  N=${3:-600}; cd "$R"
  mapfile -t F < <(git ls-files 'miniagi/*.mojo' 'miniagi/*.sh' 'docs/*.md' 'kernels/*.mojo' 'bench/*.sh' 'tools/*.mojo' 'serve/*.mojo' | rnd -n "$N")
  N=${#F[@]}
  W=(zinit gpu-wait WMMA BARO_TMAX rmsnorm softmax tokenizer checkpoint warmup bf16 int8 prefill decode MoE flash attention gguf vocab)
  i=0
  for f in "${F[@]}"; do
    i=$((i + 1)); d=$(dirname "$f"); b=$(basename "$f"); e=${b##*.}
    case $((i % 6)) in
    0) s=$(jq -nc --arg f "$f" '{name: "run_js", key: "code", qs: ["How many lines does \($f) have?", "Count the lines of \($f)."],
         think: "Read \($f) and count its lines.", val: "const t = await tools.read(\"\($f)\");\nreturn t.split(\"\\n\").length;"}')
       emit "$f" "$s" "$(call "$s")" 'select(.r | test("^[0-9]+$")) | {think: "The tool returned \(.r).", answer: "\(.spec.qs[0] | capture("does (?<f>.*) have").f) has \(.r) lines."}' ;;
    1) g=${F[$(( (i * 7) % N ))]}; [ "$g" != "$f" ] || continue
       s=$(jq -nc --arg a "$f" --arg b "$g" '{name: "run_js", key: "code", a: $a, b: $b, qs: ["Which is longer, \($a) or \($b)?", "Compare the line counts of \($a) and \($b)."],
         think: "Read both files at once and count lines.", val: "const [a, b] = await Promise.all([tools.read(\"\($a)\"), tools.read(\"\($b)\")]);\nreturn [a.split(\"\\n\").length, b.split(\"\\n\").length];"}')
       emit "$f|$g" "$s" "$(call "$s")" '(.r | fromjson? // empty) as $n | select(($n | length) == 2) | .spec as $s
         | {think: "\($s.a) has \($n[0]) lines, \($s.b) has \($n[1]).", answer: (if $n[0] == $n[1] then "Both have \($n[0]) lines." elif $n[0] > $n[1] then "\($s.a) is longer: \($n[0]) lines against \($n[1])." else "\($s.b) is longer: \($n[1]) lines against \($n[0])." end)}' ;;
    2) [ "$e" = mojo ] || continue
       fn=$( (grep -ho '^def [a-z_][a-z_0-9]*' "$f" || true) | rnd -n 1 | cut -c5-); [ -n "$fn" ] && [ "$fn" != main ] || continue
       s=$(jq -nc --arg n "$fn" '{name: "run_js", key: "code", fn: $n, qs: ["Where is \($n) defined?", "Find the definition of \($n)."],
         think: "Grep the Mojo files for def \($n).", val: "return await tools.grep(\"^def \($n)\\\\(\", {glob: \"*.mojo\"});"}')
       emit "$fn" "$s" "$(call "$s")" '[.r | split("\n")[] | select(test(":[0-9]+:def ")) | capture("^(?<p>[^:]+):(?<l>[0-9]+):")] as $h | select(($h | length) > 0 and ($h | length) <= 5 and (.r | utf8bytelength) < 1150) | .spec.fn as $n
         | {think: "\($h | length) hit(s).", answer: (if ($h | length) == 1 then "\($n) is defined in \($h[0].p) at line \($h[0].l)." else "\($n) is defined in \($h | length) places: \([$h[:3][] | "\(.p):\(.l)"] | join(", "))." end)}' ;;
    3) s=$(jq -nc --arg d "$d" --arg e "$e" '{name: "run_js", key: "code", d: $d, e: $e, qs: ["How many .\($e) files are under \($d)?", "List the .\($e) files in \($d)."],
         think: "Glob \($d) for *.\($e).", val: "return await tools.glob(\"*.\($e)\", {path: \"\($d)\"});"}')
       emit "$d.$e" "$s" "$(call "$s")" '[.r | split("\n")[] | select(length > 0)] as $l | select(($l | length) > 0 and (.r | utf8bytelength) < 1150 and (.r | startswith("error") | not)) | .spec as $s
         | {think: "The glob returned \($l | length) path(s).", answer: "\($s.d) has \($l | length) .\($s.e) file(s), for example \($l[:3] | join(", "))."}' ;;
    4) [ "$e" = md ] || continue
       s=$(jq -nc --arg f "$f" '{name: "run_js", key: "code", f: $f, qs: ["What is the title of \($f)?", "What heading does \($f) open with?"],
         think: "Read the first lines of \($f) and take the # line.", val: "const t = await tools.read(\"\($f)\", {limit: 8});\nreturn t.split(\"\\n\").find(l => l.startsWith(\"# \")) || \"no title\";"}')
       emit "$f" "$s" "$(call "$s")" 'select(.r | startswith("# ")) | {think: "The first heading is \(.r).", answer: "The title of \(.spec.f) is \"\(.r[2:])\"."}' ;;
    5) w=${W[$((i % ${#W[@]}))]}
       s=$(jq -nc --arg d "$d" --arg w "$w" '{name: "run_js", key: "code", d: $d, w: $w, qs: ["Which files under \($d) mention \($w)?", "Search \($d) for \($w)."],
         think: "Grep \($d) for \($w), file names only.", val: "return await tools.grep(\"\($w)\", {path: \"\($d)\", output_mode: \"files_with_matches\"});"}')
       emit "$d|$w" "$s" "$(call "$s")" '[.r | split("\n")[] | select(length > 0)] as $l | select((.r | utf8bytelength) < 1150 and (.r | startswith("error") | not)) | .spec as $s
         | {think: "\($l | length) file(s) matched.", answer: (if ($l | length) == 0 then "No file under \($s.d) mentions \($s.w)." else "\($l | length) file(s) under \($s.d) mention \($s.w): \($l[:3] | join(", "))\(if ($l | length) > 3 then ", ..." else "" end)." end)}' ;;
    esac
  done ;;
brain)
  N=${3:-500}
  mapfile -t F < <(find ~/Brain/mojo/mojo-baro ~/Brain/LocalTraining ~/Brain/research/notes ~/Brain/newera -maxdepth 1 -name '*.md' | rnd -n "$N")
  for p in "${F[@]}"; do
    b=$(basename "$p" .md)
    q=$(sed -E 's/^[0-9]{4}-[0-9]{2}-[0-9]{2}-//; s/^[0-9]{4}\.[0-9]{4,5}(v[0-9])?-//; s/[-_]+/ /g' <<< "$b")
    [ "$(wc -w <<< "$q")" -ge 2 ] || continue
    s=$(jq -nc --arg q "$q" --arg b "$b" '{name: "brain_ask", key: "query", val: $q, b: $b, qs: ["What do our notes say about \($q)?", "Find our note on \($q)."],
      think: "Our notes may cover \($q). Search them."}')
    emit "$b" "$s" "$(call "$s")" '.spec.b as $b | [.r | split("\n")[] | select(split(":")[0] | contains($b))][0] // empty | capture("^(?<p>[^:]+):(?<l>[0-9-]+) \\| ?(?<t>.*)$")
      | {think: "The hit \(.p) matches the topic.", answer: ("Our note \(.p) (lines \(.l)) covers it" + (if (.t | length) > 0 then ": \(.t)" else "." end))}'
  done ;;
web)
  N=${3:-150}
  HL=$HOME/iTools/.archive/py/browser-cdp/cdp-headless/cdp-headless.py
  export CDP_PORT; CDP_PORT=$(python3 "$HL" --name toolgen | tail -1); trap 'python3 "$HL" --kill "$CDP_PORT" > /dev/null 2>&1 || true' EXIT
  mapfile -t U < <({ sed 's|^|https://en.wikipedia.org/wiki/|' "$H/toolgen-wiki.txt"
                     for m in json os re pathlib itertools functools collections subprocess argparse csv math random statistics datetime; do
                       echo "https://docs.python.org/3/library/$m.html"; done; } | rnd -n "$N")
  for u in "${U[@]}"; do
    t=$(sed -E 's|.*/wiki/||; s|.*/library/([a-z]+)\.html|Python \1 module|; s/_/ /g; s/%28/(/g; s/%29/)/g' <<< "$u")
    kw=$(sed -E 's/^Python ([a-z]+) module$/\1/; s/[ (].*//' <<< "$t" | tr 'A-Z' 'a-z')
    s=$(jq -nc --arg u "$u" --arg t "$t" --arg kw "$kw" '{name: "web_fetch", key: "url", val: $u, kw: $kw, qs: ["What is \($t)? Read \($u).", "Fetch \($u) and say what it is about."],
      think: "The page \($u) has it. Fetch it."}')
    emit "$u" "$s" "$(call "$s")" '.spec.kw as $kw | [.r | split("\n")[] | select(test("^(For |This article|Find sources|Duration|Source code|Learn how|Not to be confused)") | not)
      | splits("(?<=[.!?]) +") | select(test(" (is|are|was|were|refers to|provides|implements|contains) ")) | select(ascii_downcase | contains($kw))
      | select(length > 30)][0] // empty | {think: "The first paragraph answers it.", answer: .}'
  done ;;
calc)
  N=${3:-800}
  # A op B with seeded operands; two phrasings per call; the answer is the real calc result
  mapfile -t P < <(awk -v n="$N" 'BEGIN { srand(7); for (i = 0; i < n; i++) {
      a = int(rand() * (i % 3 == 0 ? 1000 : 100)) + 2; b = int(rand() * (i % 3 == 1 ? 1000 : 50)) + 2; o = i % 5
      if (o == 3) a = a * b
      print a, b, o } }')
  for line in "${P[@]}"; do
    read -r a b o <<< "$line"
    case $o in
      0) op='*'; w=times; q1="What is $a times $b?"; q2="Multiply $a by $b." ;;
      1) op='+'; w=plus; q1="What is $a plus $b?"; q2="Add $a and $b." ;;
      2) op='-'; w=minus; q1="What is $a minus $b?"; q2="Subtract $b from $a." ;;
      3) op='/'; w="divided by"; q1="What is $a divided by $b?"; q2="Divide $a by $b." ;;
      4) op='*'; w=times; q1="$a boxes hold $b items each. How many items are there?"; q2="How many items are in $a boxes of $b?" ;;
    esac
    s=$(jq -nc --arg e "$a $op $b" --arg q1 "$q1" --arg q2 "$q2" --arg w "$a $w $b" '{name: "calc", key: "expr", val: $e, w: $w, qs: [$q1, $q2],
      think: "Compute \($e) with the calculator."}')
    emit "$a$op$b" "$s" "$(call "$s")" 'select(.r | test("^-?[0-9]+(\\.[0-9]+)?$")) | {think: "The calculator returned \(.r).", answer: "\(.spec.w) is \(.r)."}'
  done ;;
*) fail kind "js | brain | web | calc" ;;
esac
echo "toolgen $K train $(wc -l < "$O/$K.train.jsonl") heldout $(wc -l < "$O/$K.heldout.jsonl") -> $O"
