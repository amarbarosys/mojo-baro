#!/usr/bin/env bash
# usage: bench/ailab/make-states.sh [COUNT DIR]   (re)writes DIR/s01..sCOUNT.json, deterministic (default 20 states/).
# The 20 states are the parity set; `make-states.sh 104 states-tp` is the throughput set (one fresh state per request).
# Each file is one OpenAI chat request: the shared rules prefix (rules.txt) as system, one body's state
# (street-sim agent_bridge.gd _state shape + events + diary tail) as user, the ailab tool set, thinking off.
set -euo pipefail
cd "$(dirname "$0")"
command -v jq >/dev/null || { echo "FAIL deps: jq missing"; exit 1; }
count=${1:-20}; dir=${2:-states}
mkdir -p "$dir"
names=(Ada Bram Cleo Dov Esme Fynn Gia Hugo Ines Jory Kaya Lev Mira Nils Odette Pavel Quinn Rosa Sami Tove)
backs=(evicted ex_prisoner runaway addict migrant)
kinds=(Players Npcs Police Cars Containers)
events=("a man shouted at you to get off his bench" "it started to rain" "a police officer walked past and looked at you"
  "someone dropped a coin near you" "your stomach hurts" "the soup kitchen on Market Street opens at 7"
  "a stranger asked you for a cigarette" "a car alarm went off nearby" "you found nothing in the last bin"
  "a woman gave you 50 cents")
diaries=("Day 1: the fountain by the park is free water." "Bram took my cardboard while I slept. Do not sleep near him."
  "The can machine on 4th pays 25 cents a can." "Police chase you at heat 3. Keep heat low."
  "Begging at the station spot pays best before noon." "Cleo shared her food. Help her back.")
tools=$(jq -n '
  def t(n; d; p; r): {type:"function",function:{name:n,description:d,parameters:{type:"object",
    properties:(p + {reason:{type:"string",description:"one line: why this action"}}),required:(r + ["reason"])}}};
  [t("state";"Read position, needs, health, heat, items, worn clothes, hour, things within 25 m.";{};[]),
   t("actions";"List every input action name usable with hold and press.";{};[]),
   t("hold";"Hold an input action for some seconds, e.g. move_forward.";{action:{type:"string"},seconds:{type:"number"}};["action","seconds"]),
   t("press";"Tap an input action once, e.g. interact.";{action:{type:"string"}};["action"]),
   t("turn";"Turn right by degrees, negative turns left.";{degrees:{type:"number"}};["degrees"]),
   t("say";"Say one short sentence out loud.";{text:{type:"string"}};["text"]),
   t("diary";"Write one line in your diary.";{text:{type:"string"}};["text"])]')
rules=$(cat rules.txt)
for i in $(seq 0 $((count - 1))); do
  n=${names[$((i % 20))]}; [ "$i" -lt 20 ] || n="$n $((i / 20 + 1))"; b=${backs[$((i % 5))]}
  hour=$(( (i * 7 + 5) % 24 ))
  near='[]'
  for k in 0 1 2; do
    g=${kinds[$(( (i + k * 2) % 5 ))]}
    nm=${names[$(( (i + k + 3) % 20 ))]}; [ "$g" = Players ] || nm="${g,,}_$(( (i * 3 + k) % 9 ))"
    near=$(jq -c --arg g "$g" --arg nm "$nm" --argjson x "$(( (i * 13 + k * 7) % 41 - 20 )).5" \
      --argjson z "$(( (i * 11 + k * 5) % 37 - 18 )).0" '. + [{kind:$g,name:$nm,x:$x,z:$z}]' <<<"$near")
  done
  state=$(jq -c -n --argjson i "$i" --arg b "$b" --argjson hour "$hour" --argjson near "$near" '{
    playing:true, x:(($i*17)%60-30+0.25), y:0.0, z:(($i*23)%50-25+0.5), yaw:(($i*37)%360),
    hp:(100-($i*9)%70), state:"ok", hunger:(($i*29)%95+3), warmth:(($i*41)%90+8), energy:(($i*19)%85+10),
    thirst:(($i*31)%92+5), heat:($i%4), items:({cash:(($i*137)%3000), can:($i%6)} + (if $i%3==0 then {food_scrap:1} else {} end)),
    worn:["hoodie","jeans","shoes"], weapon:(if $i%5==1 then "pipe" else "" end), backstory:$b, hour:$hour, near:$near}')
  ev1=${events[$((i % 10))]}; ev2=${events[$(( (i * 3 + 1) % 10 ))]}
  d1=${diaries[$((i % 6))]}; d2=${diaries[$(( (i + 2) % 6 ))]}
  user=$(printf 'You are %s. Backstory: %s.\nState: %s\nEvents since your last action:\n- %s\n- %s\nYour diary, last lines:\n- %s\n- %s\nChoose your next action.' \
    "$n" "$b" "$state" "$ev1" "$ev2" "$d1" "$d2")
  f=$(printf '%s/s%02d.json' "$dir" $((i + 1)))
  jq -n --arg sys "$rules" --arg user "$user" --argjson tools "$tools" '{
    model:"ornith", messages:[{role:"system",content:$sys},{role:"user",content:$user}], tools:$tools,
    tool_choice:"required", max_tokens:16000, temperature:0, chat_template_kwargs:{enable_thinking:false}}' > "$f"
done
ls "$dir"/*.json | wc -l | xargs -I{} echo "wrote {} states in $dir"
