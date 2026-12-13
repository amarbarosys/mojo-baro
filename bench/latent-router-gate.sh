#!/usr/bin/env bash
set -euo pipefail
VOICE_ENGINE=${1:?} VOICE_PACK=${2:?} SPEC_ENGINE=${3:?} SPEC_PACK=${4:?} OUT=${5:?}
mkdir -p "$OUT"
export VOICE_ENGINE VOICE_PACK SPEC_ENGINE SPEC_PACK LATENT_SOCK="$OUT/latent.sock" PORT=8199 DIFFICULTY_THRESH=8 LATENT_H=1024 N_GEN=16
python3 bench/latent_router_server.py > "$OUT/server.log" 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 50); do grep -q READY "$OUT/server.log" && break; sleep 0.2; done
# voice-alone baseline for easy prompt
python3 - <<'PY' > "$OUT/baseline_easy.ids"
import json,os,subprocess
from pathlib import Path
engine=os.environ['VOICE_ENGINE']; pack=os.environ['VOICE_PACK']; prompt=[1,2,3,4,5]
d=Path(pack); (d/'prompt-tokens.txt').write_text(' '.join(map(str,prompt))+'\n')
env=os.environ.copy(); env.update({'BARO_PACK':str(d),'MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT':'10','BARO_GEN':'16'})
p=subprocess.run([engine],capture_output=True,text=True,env=env,timeout=120)
for line in (p.stdout+p.stderr).splitlines():
    if line.startswith('generated:'):
        print(line.replace('generated:','').strip())
        break
PY
# untouched request (easy)
curl -s http://127.0.0.1:8199/v1/chat/completions -d '{"id":"easy","prompt_tokens":[1,2,3,4,5]}' > "$OUT/easy.json"
# touched request (hard)
curl -s http://127.0.0.1:8199/v1/chat/completions -d '{"id":"hard","prompt_tokens":[9,8,7,6,5,4,3,2,1,2,3]}' > "$OUT/hard.json"
# specialist-alone for hard (blinded compare reference)
python3 - <<'PY' > "$OUT/spec_hard.ids"
import json,os,subprocess
from pathlib import Path
engine=os.environ['SPEC_ENGINE']; pack=os.environ['SPEC_PACK']; prompt=[9,8,7,6,5,4,3,2,1,2,3]
d=Path(pack); (d/'prompt-tokens.txt').write_text(' '.join(map(str,prompt))+'\n')
env=os.environ.copy(); env.update({'BARO_PACK':str(d),'MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT':'10','BARO_GEN':'16'})
p=subprocess.run([engine],capture_output=True,text=True,env=env,timeout=120)
for line in (p.stdout+p.stderr).splitlines():
    if line.startswith('generated:'):
        print(line.replace('generated:','').strip())
        break
PY
OUT_DIR="$OUT" python3 - <<'PY'
import json,os
out=os.environ['OUT_DIR']
easy=json.load(open(out+'/easy.json'))
hard=json.load(open(out+'/hard.json'))
base=open(out+'/baseline_easy.ids').read().strip()
spec=open(out+'/spec_hard.ids').read().strip()
easy_ids=' '.join(map(str,easy['ids']))
gate1 = (easy['latent_bytes']==0 and easy['touched']==False and easy_ids==base)
receipt={
 'mapping':{'reflex':'heuristic','voice(9B-role)':'metis73m','specialist(35B-role)':'metis63m','note':'only metis+qwen on disk; role mapping explicit proof-of-mechanism'},
 'gate1_untouched_zero_latent_bytes_and_ids_match_voice_alone': gate1,
 'untouched':{'latent_bytes':easy['latent_bytes'],'ids_match_voice_alone':easy_ids==base,'ids':easy_ids,'voice_alone':base},
 'touched':{'latent_bytes':hard['latent_bytes'],'touched':hard['touched'],'voice_or_specialist_ids':' '.join(map(str,hard['ids'])), 'specialist_alone_ids':spec},
 'blinded_compare':{'A':' '.join(map(str,hard['ids'])),'B':spec,'same':' '.join(map(str,hard['ids']))==spec,'note':'blinded labels only; no human preference => felt smarter UNVERIFIED'},
}
open(out+'/receipt.json','w').write(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2))
print('PASS gate1' if gate1 else 'FAIL gate1')
raise SystemExit(0 if gate1 else 1)
PY
