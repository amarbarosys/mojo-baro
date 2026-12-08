#!/usr/bin/env bash
# metis-tools: run one Metis tool call, print its result as the model sees it (redacted, cut to MAXR bytes).
# The training data (toolgen.sh) and the chat harness (metis-chat.sh) both call this, so both see the same bytes.
#   metis-tools NAME ARGS_JSON      NAME = calc | brain_ask | web_fetch | run_js
# calc: .work/calc. brain_ask: brain-ask --brief (top 5 Brain hits, score dropped). web_fetch: amarbaro-devtools CDP in its
# own new tab, closed after (never the user's tab), prose lines only. run_js: one async JS body under node --permission,
# read-only on the repo and ~/Brain (no write, exec, net, env); tools.read(path, {offset, limit}),
# tools.grep(regex, {path, glob, output_mode}), tools.glob(pattern, {path}); a non-string return value comes back as JSON.
# Env: MAXR (1200 bytes), DEVTOOLS (~/Projects/tools/amarbaro-devtools), CDP_PORT (9333).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
N=${1:?NAME}; A=${2:?ARGS_JSON}
R=$(cd "$(dirname "$0")/../.." && pwd)
MAXR=${MAXR:-1200}
arg() { jq -r --arg k "$1" '(if type == "string" then (fromjson? // {}) else . end) | .[$k] // "" | tostring' <<< "$A"; }
redact() {
  sed -E -e 's/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/[REDACTED]/g' \
    -e 's/(sk-|ghp_|gho_|github_pat_|hf_|xox[abp]-|AKIA)[A-Za-z0-9_-]{10,}/[REDACTED]/g' \
    -e 's/[A-Za-z0-9+_=]{40,}/[REDACTED]/g' \
    -e 's/((password|passwd|token|secret|api[_-]?key)["'"'"']?[[:space:]]*[:=][[:space:]]*)[^[:space:],;]+/\1[REDACTED]/Ig'
}
cut_utf8() { head -c "$MAXR" | iconv -f utf-8 -t utf-8 -c; }

JS='const fs=require("fs"),P=require("path");for(const k in process.env)delete process.env[k];
const R=process.argv[2],code=process.argv[1],SKIP=new Set([".git",".work","node_modules",".pixi",".venv","__pycache__"]);
const abs=p=>P.isAbsolute(p)?p:P.join(R,p),rel=p=>p.startsWith(R+"/")?p.slice(R.length+1):p;
const g2r=g=>new RegExp("^"+g.replace(/[.+^${}()|[\]\\]/g,"\\$&").replace(/\*\*\//g,"(.*/)?").replace(/\*/g,"[^/]*").replace(/\?/g,".")+"$");
function*walk(d){for(const e of fs.readdirSync(d,{withFileTypes:true})){if(SKIP.has(e.name))continue;const f=P.join(d,e.name);
 if(e.isDirectory())yield*walk(f);else if(e.isFile())yield f}}
const tools={
 read:async(p,o={})=>{const L=fs.readFileSync(abs(p),"utf8").split("\n"),s=(o.offset||1)-1;return L.slice(s,o.limit?s+o.limit:undefined).join("\n")},
 glob:async(g,o={})=>{const b=abs(o.path||"."),re=g2r(g),out=[];for(const f of walk(b)){const r=P.relative(b,f);
  if(re.test(r)||(!g.includes("/")&&re.test(P.basename(f))))out.push(rel(f));if(out.length>=100)break}return out.join("\n")},
 grep:async(pat,o={})=>{const b=abs(o.path||"."),re=new RegExp(pat),gr=o.glob?g2r(o.glob):null,out=[];
  const files=fs.statSync(b).isFile()?[b]:walk(b);
  for(const f of files){if(gr&&!gr.test(P.basename(f)))continue;if(fs.statSync(f).size>1e6)continue;
   const L=fs.readFileSync(f,"utf8").split("\n");let hit=false;
   for(let i=0;i<L.length&&out.length<50;i++)if(re.test(L[i])){hit=true;if(o.output_mode!=="files_with_matches")out.push(rel(f)+":"+(i+1)+":"+L[i].slice(0,160))}
   if(hit&&o.output_mode==="files_with_matches")out.push(rel(f));if(out.length>=50)break}return out.join("\n")}};
(async()=>{try{const v=await (new Function("tools","return (async()=>{"+code+"})()"))(tools);
 process.stdout.write(typeof v==="string"?v:JSON.stringify(v))}catch(e){process.stdout.write("error: "+e.message.split(R+"/").join(""))}})();'

FETCH='import sys
sys.path.insert(0, sys.argv[1])
from amarbaro_devtools import CDP, validate_url
url, port = sys.argv[2], int(sys.argv[3])
validate_url(url)
c = CDP(port, "")
tab = c.open(url, wait=True, timeout=20)
try:
    d = CDP(port, tab)
    d.wait_for(text="", idle=True, timeout=15)
    t = d.read() or ""
finally:
    c.close(tab)
print("\n".join(l.strip() for l in t.split("\n") if len(l.split()) >= 8))'

case "$N" in
  calc) out=$("$R/.work/calc" "$(arg expr)" 2>/dev/null || echo error) ;;
  brain_ask) q=$(arg query); [ -n "$q" ] || fail args "brain_ask needs query"
             # a runaway query (hundreds of words of model text) costs cois recall 2.5-3.7 GB and minutes: 60 s cap
             out=$(timeout 60 brain-ask --brief "$q" 2>/dev/null | sed -E 's/^([^ ]+) [0-9.]+ \| /\1 | /') || out=""
             [ -n "$out" ] || out="error: brain_ask timed out" ;;
  web_fetch) u=$(arg url); [[ "$u" =~ ^https?:// ]] || fail args "web_fetch needs an http(s) url"
             out=$(timeout 45 python3 -c "$FETCH" "${DEVTOOLS:-$HOME/Projects/tools/amarbaro-devtools}" "$u" "${CDP_PORT:-9333}" 2>/dev/null || echo "error: fetch failed") ;;
  run_js) c=$(arg code); [ -n "$c" ] || fail args "run_js needs code"
          out=$(cd "$R" && env -i PATH=/usr/bin timeout 10 node --permission --allow-fs-read="$R" --allow-fs-read="$HOME/Brain" \
                -e "$JS" "$c" "$R" 2>/dev/null || echo "error: run_js failed or timed out") ;;
  *) fail name "unknown tool $N (calc | brain_ask | web_fetch | run_js)" ;;
esac
printf '%s' "$out" | redact | cut_utf8
