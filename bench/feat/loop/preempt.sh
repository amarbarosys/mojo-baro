#!/usr/bin/env bash
# Preemption gate of lane features T2 (item 21): usage preempt.sh OUTDIR RECEIPTDIR SEQS_ENGINE KQ_PACK
# One BARO_SEQS=3 engine per run (built with -D BARO_SEQ_CAP=4 -D BARO_SLOTS=2). A low-priority request L (priority 1) runs alone,
# then with a burst of three priority-9 requests that arrives 1.5 s after L; the burst has to park L (all 3 slots busy).
# Ids of L must be equal with and without the burst at T = 0 and at T = 0.8 (seed 11), L's done line must say preempted >= 1,
# and the first-token time of the last burst request must be lower with BARO_PREEMPT=1 than with BARO_PREEMPT=0.
set -u
OUT=$1; RC=$2; ENGINE=$3; KQ=$4
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$ROOT/.venv/bin/python3
LOG=$OUT/preempt.log
: > "$LOG"
mk() { # mk TEMP OUTFILE: L, then the burst lines
  "$PY" - "$1" "$2" <<'PYEOF'
import json, sys, glob
temp = float(sys.argv[1])
P = [[int(x) for x in open(f).read().split()] for f in sorted(glob.glob('bench/mtp-prompts/p*.tokens'))]
L = {'id': 1, 'prompt': P[0], 'n': 256, 'priority': 1, 'temperature': temp, 'seed': 11, 'spec': False}
B = [{'id': 10 + i, 'prompt': P[1 + i], 'n': 128, 'priority': 9, 'temperature': temp, 'seed': 11, 'spec': False} for i in range(3)]
open(sys.argv[2] + '.L', 'w').write(json.dumps(L, separators=(',', ':')) + '\n')
open(sys.argv[2] + '.B', 'w').write(''.join(json.dumps(b, separators=(',', ':')) + '\n' for b in B))
PYEOF
}
JOB=$OUT/preempt-job.sh
echo "#!/usr/bin/env bash" > "$JOB"
echo "cd $ROOT" >> "$JOB"
addrun() { # addrun LABEL TEMP BURST(0|1) PREEMPT(0|1): one engine process per run, all runs in ONE gpu-wait job
  local label=$1 temp=$2 burst=$3 pre=$4 f=$OUT/preempt-$1
  mk "$temp" "$f"
  local feed="cat $f.L"
  [ "$burst" = 1 ] && feed="cat $f.L; sleep 1.5; cat $f.B"
  echo "( $feed ) | env BARO_SERVE=1 BARO_TMAX=16384 BARO_PACK=$KQ BARO_SEQS=3 BARO_KV_SHARE=1 BARO_KV_POOL=2 BARO_SPEC=0 BARO_PREEMPT=$pre $ENGINE 2> $f.out.err | while IFS= read -r l; do echo \"\$(date +%s.%N) \$l\"; done > $f.out" >> "$JOB"
}
addrun t0-alone 0 0 1
addrun t0-burst 0 1 1
addrun t0-burst-nopre 0 1 0
addrun t8-alone 0.8 0 1
addrun t8-burst 0.8 1 1
chmod +x "$JOB"
gpu-wait run --shared --vram 16 --mem 16 --timeout 2400 --cwd "$ROOT" --label loop-preempt -- bash "$JOB"
for n in t0-alone t0-burst t0-burst-nopre t8-alone t8-burst; do echo "ran $n -> $(grep -c '"tok"' "$OUT/preempt-$n.out" 2>/dev/null) tok lines" >> "$LOG"; done
"$PY" - "$OUT" "$RC" <<'PYEOF' | tee -a "$LOG"
import json, re, sys
out, rc = sys.argv[1], sys.argv[2]
def load(name):
    toks, done, first, ready = {}, {}, {}, False
    for line in open('%s/preempt-%s.out' % (out, name), errors='replace'):
        t, _, rest = line.partition(' ')
        rest = rest.strip()
        if not rest.startswith('{'):
            continue
        try:
            d = json.loads(rest)
        except Exception:
            continue
        if d.get('ready'): ready = True
        elif 'tok' in d:
            toks.setdefault(d['id'], []).append(d['tok']); first.setdefault(d['id'], float(t))
        elif d.get('done'): done[d['id']] = d
    return ready, toks, done, first
res = {n: load(n) for n in ('t0-alone', 't0-burst', 't0-burst-nopre', 't8-alone', 't8-burst')}
bad = [n for n, r in res.items() if not r[0] or len(r[1].get(1, [])) != 256]
if bad:
    print('VOID runs without a ready line or 256 ids for L: %s' % bad); sys.exit(2)
eq0 = res['t0-alone'][1][1] == res['t0-burst'][1][1]
eq8 = res['t8-alone'][1][1] == res['t8-burst'][1][1]
p0 = res['t0-burst'][2].get(1, {}).get('preempted', 0)
p8 = res['t8-burst'][2].get(1, {}).get('preempted', 0)
nopre = res['t0-burst-nopre'][2].get(1, {}).get('preempted', 0)
n_done = all(len(r[2]) == 4 for n, r in res.items() if 'burst' in n) and all(r[2].get(1, {}).get('n') == 256 for r in res.values())
# first-token time of the last burst request, relative to the first token of L in the same run
def lag(name):
    _, toks, _, first = res[name]
    return first[12] - first[1]
lag_pre, lag_no = lag('t0-burst'), lag('t0-burst-nopre')
rows = ['T=0 ids equal %s (preempted %d), T=0.8 ids equal %s (preempted %d), no-preempt run preempted %d, all done lines n=256/4 %s' % (eq0, p0, eq8, p8, nopre, n_done),
        'first token of the last burst request after the first token of L: preempt on %.2f s, preempt off %.2f s' % (lag_pre, lag_no)]
open(rc + '/preempt-summary.txt', 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows))
ok = eq0 and eq8 and p0 >= 1 and p8 >= 1 and nopre == 0 and n_done and lag_pre < lag_no
print('PREEMPT_OK' if ok else 'PREEMPT_FAIL')
sys.exit(0 if ok else 1)
PYEOF
