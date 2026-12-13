#!/usr/bin/env bash
# Draft-source speed arms of lane features T2 (prereg.md section 5): usage perf.sh q4|kq
# One gpu-wait job per pack, arms alternate inside it (round 1: every arm, round 2: every arm, round 3), one engine process per
# arm per round, 20 mtp prompts, n = 256, BARO_TMAX 16384. The suffix process serves two passes over the same 20 prompts:
# pass 1 is "suffix cold" (the corpus fills as requests finish), pass 2 is "suffix warm" (upper bound by construction).
# The arm parameters are read back from the done lines (path, draft_src), never from the command line.
set -u
PACKNAME=${1:?q4|kq}
cd "$(dirname "$0")/../../.."
ROOT=$PWD
. "$ROOT/bench/min16k.sh"
min16k 16384 16000
OUT=$ROOT/.work/feat/loop/perf-$PACKNAME
RC=$ROOT/exchange/receipts/features/loop
ENG=${ENG:-$ROOT/.work/feat/loop/out/engine-dense}
PY=$ROOT/.venv/bin/python3
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT" "$RC"
if [ "$PACKNAME" = q4 ]; then
  PACK=$ROOT/.work/engine-pack-q4
  ARMS="P0 M N NM S"
else
  PACK=$HOME/.cache/baro/ornith-1.5-9b/packs/kq
  ARMS="P0 N S"
fi
"$PY" - "$OUT" <<'PYEOF'
import json, sys, glob
out = sys.argv[1]
P = [[int(x) for x in open(f).read().split()] for f in sorted(glob.glob('bench/mtp-prompts/p*.tokens'))]
one = ''.join(json.dumps({'id': i + 1, 'prompt': p, 'n': 256}, separators=(',', ':')) + '\n' for i, p in enumerate(P))
two = one + ''.join(json.dumps({'id': 101 + i, 'prompt': p, 'n': 256}, separators=(',', ':')) + '\n' for i, p in enumerate(P))
open(out + '/one.jsonl', 'w').write(one)
open(out + '/two.jsonl', 'w').write(two)
PYEOF
armenv() { case $1 in
  P0) echo "BARO_SPEC=0";; M) echo "BARO_SPEC=1";; N) echo "BARO_SPEC=0 BARO_NGRAM=1";; NM) echo "BARO_SPEC=1 BARO_NGRAM=1";; S) echo "BARO_SPEC=0 BARO_SUFFIX=1";; esac; }
JOB=$OUT/job.sh
{
  echo "#!/usr/bin/env bash"
  echo "cd $ROOT"
  echo "for r in $(seq -s ' ' 1 "$ROUNDS"); do"
  for a in $ARMS; do
    req=one; [ "$a" = S ] && req=two
    echo "  env BARO_SERVE=1 BARO_TMAX=16384 BARO_PACK=$PACK $(armenv "$a") $ENG < $OUT/$req.jsonl > $OUT/r\$r-$a.out 2> $OUT/r\$r-$a.err"
  done
  echo "done"
} > "$JOB"
chmod +x "$JOB"
echo "perf $PACKNAME: arms $ARMS, $ROUNDS rounds, one gpu-wait job"
gpu-wait run --timed --vram 10 --mem 14 --timeout 5400 --cwd "$ROOT" --label "loop-perf-$PACKNAME" -- bash "$JOB"
"$PY" - "$OUT" "$RC/perf-$PACKNAME.txt" "$ARMS" "$ROUNDS" "$PACKNAME" <<'PYEOF' | tee "$OUT/perf.table"
import json, statistics, sys
out, rc, arms, rounds, pack = sys.argv[1], sys.argv[2], sys.argv[3].split(), int(sys.argv[4]), sys.argv[5]
def load(path):
    runs = {}
    ready = False
    for line in open(path, errors='replace'):
        line = line.strip()
        if not line.startswith('{'): continue
        try: d = json.loads(line)
        except Exception: continue
        if d.get('ready'): ready = True
        elif d.get('done'): runs[d['id']] = d
    return ready, runs
def stats(runs, ids):
    v = [runs[i]['tok_s'] for i in ids if i in runs]
    paths = sorted({runs[i].get('path', '?') for i in ids if i in runs})
    src = {'mtp': [0, 0], 'ngram': [0, 0], 'suffix': [0, 0]}
    for i in ids:
        for k, a in (runs.get(i, {}).get('draft_src') or {}).items():
            src[k][0] += a[0]; src[k][1] += a[1]
        if 'draft_src' not in runs.get(i, {}) and 'drafted' in runs.get(i, {}):
            src['mtp'][0] += runs[i]['drafted']; src['mtp'][1] += runs[i]['accepted']
    fails = sum(1 for i in ids if i in runs and runs[i].get('fail'))
    return (statistics.median(v) if len(v) == 20 else None), paths, src, fails
rows = ['pack %s, 20 mtp prompts, n=256, median over rounds of the per-round median tok/s_gen (min..max over rounds)' % pack,
        'arm            tok/s_gen  min..max         path        drafted/accepted (mtp, ngram, suffix)   fail']
res = {}
def add(name, per_round, paths, srcs, fails):
    ok = [x for x in per_round if x is not None]
    if len(ok) != len(per_round) or not ok:
        rows.append('%-14s VOID (a round is missing or has fewer than 20 prompts)' % name); res[name] = None; return
    res[name] = statistics.median(ok)
    tot = {k: [sum(s[k][0] for s in srcs), sum(s[k][1] for s in srcs)] for k in ('mtp', 'ngram', 'suffix')}
    rows.append('%-14s %9.1f  %.1f..%.1f   %-10s  mtp %s ngram %s suffix %s   %d' % (name, res[name], min(ok), max(ok), ','.join(sorted(set(p for ps in paths for p in ps))), tot['mtp'], tot['ngram'], tot['suffix'], sum(fails)))
for a in arms:
    pr, pp, ss, ff = [], [], [], []
    pr2, pp2, ss2, ff2 = [], [], [], []
    for r in range(1, rounds + 1):
        ready, runs = load('%s/r%d-%s.out' % (out, r, a))
        if not ready:
            pr.append(None); pr2.append(None); pp.append([]); ss.append({'mtp': [0, 0], 'ngram': [0, 0], 'suffix': [0, 0]}); ff.append(0); pp2.append([]); ss2.append(ss[-1]); ff2.append(0); continue
        m, p, s, f = stats(runs, range(1, 21)); pr.append(m); pp.append(p); ss.append(s); ff.append(f)
        if a == 'S':
            m, p, s, f = stats(runs, range(101, 121)); pr2.append(m); pp2.append(p); ss2.append(s); ff2.append(f)
    add({'S': 'suffix cold'}.get(a, a), pr, pp, ss, ff)
    if a == 'S': add('suffix warm', pr2, pp2, ss2, ff2)
txt = '\n'.join(rows) + '\n'
open(rc, 'w').write(txt)
print(txt, end='')
PYEOF
