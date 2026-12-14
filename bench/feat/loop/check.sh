#!/usr/bin/env bash
# Done check of lane features, task T2 (loop). Sends real BARO_SERVE=1 request lines (the wire of docs/design/features-lane.md
# section 3) to the lane-built dense engine under gpu-wait (BARO_TMAX 16384), compares against the base engine built from
# 652dcfd, prints one PASS/FAIL/UNVERIFIED line per check, copies the outputs to exchange/receipts/features/loop/.
# Exit 0 only when no line is FAIL or UNVERIFIED.
#   STAGES="unit inert regex jump think draft preempt perf"   (default: all but perf)
# No errexit on purpose: every stage runs and prints its own verdict. The verdict code is the python in lib.py (written
# below), exercised once against a doctored run so that it is seen to fail (stage "selftest").
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
. "$ROOT/bench/min16k.sh"
min16k 16384 16000
OUT=$ROOT/.work/feat/loop/chk
RC=$ROOT/exchange/receipts/features/loop
ENG=${ENG:-$ROOT/.work/feat/loop/out/engine-dense}
BASE=${BASE:-$ROOT/.work/feat/loop/out/engine-base}
SEQS=${SEQS:-$ROOT/.work/feat/loop/out/engine-seqs}
Q4=$ROOT/.work/engine-pack-q4
KQ=$HOME/.cache/baro/ornith-1.5-9b/packs/kq
PY=$ROOT/.venv/bin/python3
STAGES=${STAGES:-selftest unit inert regex jump think draft preempt}
mkdir -p "$OUT" "$RC"
FAILS=0
say() { echo "$*"; }
pass() { say "PASS $*"; }
fail() { say "FAIL $*"; FAILS=$((FAILS + 1)); }
unver() { say "UNVERIFIED $*"; FAILS=$((FAILS + 1)); }
stage() { [[ " $STAGES " == *" $1 "* ]]; }

cat > "$OUT/lib.py" <<'PYEOF'
import json, re, sys, statistics
from tokenizers import Tokenizer

ROOT = sys.argv[0].rsplit('/', 1)[0]
TOK = Tokenizer.from_file('.work/engine-pack-q4/tokenizer.json')
THINK_END, THINK_CLOSE, EOS = [248069], [248069, 271], 248046
PROMPTS = []
import glob
for f in sorted(glob.glob('bench/mtp-prompts/p*.tokens')):
    PROMPTS.append([int(x) for x in open(f).read().split()])
SCHEMAS = ['02_optional_params', '16_deep_nesting', '19_all_types_object', '32_tool_call_full']
PATTERNS = [r'[0-9]{3}-[0-9]{4}', r'(red|green|blue) (cat|dog)', r'[A-Z][a-z]{2,6}', r'\d{4}-\d{2}-\d{2}', r'(yes|no|maybe)',
            r'[a-f0-9]{8}', r'https?://[a-z]{3,8}\.(com|org)', r'[+-]?[0-9]{1,3}\.[0-9]{2}', r'(true|false)', r'[a-z]{3}@[a-z]{3}\.net']
QTXT = ("<|im_start|>user\nA train leaves at 3 pm at 60 km/h and another leaves at 4 pm at 80 km/h on the same track in the "
        "same direction. When does the second catch the first? Think it through.<|im_end|>\n<|im_start|>assistant\n<think>\n")


def dump(path, reqs):
    with open(path, 'w') as f:
        for r in reqs:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')


def parse(path):
    runs = {}
    errs = {}
    ready = False
    agree = []
    for line in open(path, errors='replace'):
        line = line.strip()
        m = re.match(r'forced agreement: (\d+) / (\d+)', line)
        if m:
            agree.append((int(m.group(1)), int(m.group(2))))
        if not line.startswith('{'):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get('ready'):
            ready = True
        elif 'tok' in d:
            runs.setdefault(d['id'], {'toks': [], 'done': None})['toks'].append(d['tok'])
        elif d.get('done'):
            runs.setdefault(d['id'], {'toks': [], 'done': None})['done'] = d
        elif 'error' in d:
            errs[d['id']] = d['error']
    return ready, runs, errs, agree


def text(ids):
    return TOK.decode(ids, skip_special_tokens=False)


def cmd_inert_reqs(out):
    dump(out, [{'id': i + 1, 'prompt': p, 'n': 64} for i, p in enumerate(PROMPTS)])


def cmp_inert(a, b):
    ra, A, _, _ = parse(a)
    rb, B, _, _ = parse(b)
    if not (ra and rb):
        return 'VOID: an engine printed no ready line'
    if len(A) != 20 or len(B) != 20:
        return 'FAIL runs %d/%d of 20' % (len(A), len(B))
    same_ids = sum(1 for i in A if i in B and A[i]['toks'] == B[i]['toks'] and len(A[i]['toks']) == 64)
    same_path = sum(1 for i in A if i in B and A[i]['done'] and B[i]['done'] and A[i]['done'].get('path') == B[i]['done'].get('path') and A[i]['done'].get('fail') == 0 and B[i]['done'].get('fail') == 0)
    new = [k for i in B for k in (B[i]['done'] or {}) if k in ('gforced', 'think_tokens', 'think_forced', 'draft_src', 'preempted')]
    if same_ids == 20 and same_path == 20 and not new:
        return 'PASS'
    return 'FAIL ids equal %d/20 path equal %d/20 new done words %s' % (same_ids, same_path, sorted(set(new)))


def cmd_regex_reqs(out):
    reqs = [{'id': 100 + i, 'prompt': PROMPTS[i % 20], 'n': 64, 'regex': p, 'reasoning': False} for i, p in enumerate(PATTERNS)]
    reqs.append({'id': 200, 'prompt': PROMPTS[0], 'n': 64, 'regex': '(abc', 'reasoning': False})
    reqs.append({'id': 201, 'prompt': PROMPTS[0], 'n': 64, 'regex': 'a{300}', 'reasoning': False})
    reqs.append({'id': 202, 'prompt': PROMPTS[0], 'n': 64, 'regex': 'x', 'reasoning': False, 'schema': {'type': 'string'}})
    dump(out, reqs)


def cmp_regex(o):
    ready, runs, errs, _ = parse(o)
    if not ready:
        return 'VOID: no ready line'
    ok = 0
    bad = []
    for i, p in enumerate(PATTERNS):
        r = runs.get(100 + i)
        t = text(r['toks']) if r else None
        if r and r['done'] and r['done'].get('grammar') == 'done' and re.fullmatch(p, t):
            ok += 1
        else:
            bad.append((p, t, r['done'].get('grammar') if r and r['done'] else None))
    named = all(errs.get(k, '').startswith('regex:') for k in (200, 201, 202))
    if ok == 10 and named:
        return 'PASS'
    return 'FAIL %d/10 fullmatch, named errors %s, bad %s, errs %s' % (ok, named, bad[:3], errs)


def cmd_jump_reqs(out):
    reqs = []
    for arm, base in (('A', 1000), ('A2', 2000), ('B', 3000)):
        for si, s in enumerate(SCHEMAS):
            schema = json.load(open('grammar/corpus/%s.json' % s))
            for pi in range(5):
                reqs.append({'id': base + si * 5 + pi, 'prompt': PROMPTS[pi], 'n': 256, 'schema': schema, 'reasoning': False,
                             'jump_forward': arm == 'B'})
    dump(out, reqs)


def cmp_jump(o, rc):
    ready, runs, errs, _ = parse(o)
    if not ready or errs:
        return 'VOID: ready %s errors %s' % (ready, errs)
    eqc = eqb = 0
    forced_by_schema = [0] * 4
    valid = 0
    mism = 0
    ta, tb = [], []
    for k in range(20):
        a, a2, b = runs.get(1000 + k), runs.get(2000 + k), runs.get(3000 + k)
        if not (a and a2 and b and a['done'] and b['done']):
            return 'VOID: run %d missing' % k
        eqc += a['toks'] == a2['toks']
        eqb += a['toks'] == b['toks']
        forced_by_schema[k // 5] += b['done'].get('gforced', 0)
        d = b['done']
        ok = d.get('grammar') == 'done' and d.get('grejected') == 0 and d.get('gdraws') == d.get('gaccepted')
        try:
            json.loads(text(b['toks']))
        except Exception:
            ok = False
        valid += ok
        ta.append(a['done']['tok_s']); tb.append(b['done']['tok_s'])
    rows = ['control A2==A %d/20, B==A %d/20, B valid %d/20, gforced per schema %s, tok_s_gen median A %.1f B %.1f ratio %.3f' % (
        eqc, eqb, valid, forced_by_schema, statistics.median(ta), statistics.median(tb), statistics.median(tb) / statistics.median(ta))]
    open(rc, 'w').write('\n'.join(rows) + '\n')
    good = eqc == 20 and eqb >= 18 and valid == 20 and all(f > 0 for f in forced_by_schema)
    return ('PASS ' if good else 'FAIL ') + rows[0]


def cmd_think_reqs(out):
    qi = TOK.encode(QTXT, add_special_tokens=False).ids
    base = {'prompt': qi, 'n': 3000, 'stop': [[EOS]]}
    te = {'think_end': THINK_END, 'think_close': THINK_CLOSE}
    reqs = [dict(base, id=1),
            dict(base, id=2, think_budget=40, **te),
            dict(base, id=3, think_budget=15000, **te),
            dict(base, id=4, think_entropy=100, think_entropy_run=8, **te),
            dict(base, id=5, think_entropy=0, **te),
            dict(base, id=6, think_budget=40)]
    dump(out, reqs)


def cmp_think(o, k=2):
    ready, R, errs, _ = parse(o)
    if not ready:
        return 'VOID: no ready line'
    d = {i: (R[i]['done'] or {}) for i in R}
    if not all(i in R for i in (1, 2, 3, 4, 5)):
        return 'VOID: runs missing %s' % sorted(R)
    under = d[2].get('think_forced') == 'budget' and d[2].get('think_tokens', 999) <= 40 + k
    cont = False
    t2 = R[2]['toks']
    for i in range(len(t2) - 1):
        if t2[i:i + 2] == THINK_CLOSE and len(t2) > i + 8:
            cont = True
    above = R[3]['toks'] == R[1]['toks'] and d[3].get('think_forced') == 'none'
    ent = d[4].get('think_forced') == 'entropy' and d[4].get('think_tokens', 999) <= 8 + k
    zero = d[5].get('think_forced') == 'none' and R[5]['toks'] == R[1]['toks']
    named = 'think_end' in errs.get(6, '')
    msg = 'budget 40: think_tokens %s forced %s continues %s; budget 15000: ids equal %s forced %s (think_tokens %s); entropy 100 run 8: tokens %s forced %s; entropy 0: none %s; no ids: %s' % (
        d[2].get('think_tokens'), d[2].get('think_forced'), cont, above, d[3].get('think_forced'), d[3].get('think_tokens'), d[4].get('think_tokens'), d[4].get('think_forced'), zero, named)
    return ('PASS ' if under and cont and above and ent and zero and named else 'FAIL ') + msg


def cmd_ref_reqs(out):
    dump(out, [{'id': i + 1, 'prompt': p, 'n': 64, 'draft': 'off', 'spec': False} for i, p in enumerate(PROMPTS)])


def cmd_draft_reqs(ref, out):
    _, R, _, _ = parse(ref)
    reqs = []
    for i, p in enumerate(PROMPTS):
        reqs.append({'id': 100 + i, 'prompt': p, 'n': 64, 'draft': 'off', 'spec': False, 'force': R[i + 1]['toks']})
    for i, p in enumerate(PROMPTS):
        reqs.append({'id': 200 + i, 'prompt': p, 'n': 64, 'draft': 'ngram', 'spec': False, 'force': R[i + 1]['toks']})
    for i, p in enumerate(PROMPTS):
        reqs.append({'id': 300 + i, 'prompt': p, 'n': 64, 'draft': 'suffix', 'spec': False})
    for i, p in enumerate(PROMPTS):
        reqs.append({'id': 400 + i, 'prompt': p, 'n': 64, 'draft': 'suffix', 'spec': False, 'force': R[i + 1]['toks']})
    dump(out, reqs)


def cmp_draft(o, rc):
    ready, R, errs, agree = parse(o)
    if not ready or errs:
        return 'VOID: ready %s errors %s' % (ready, errs)
    if len(agree) != 60:
        return 'VOID: %d forced agreement lines, want 60' % len(agree)
    pct = lambda block: [100.0 * a / c for a, c in block]
    ctl, ng, sf = pct(agree[0:20]), pct(agree[20:40]), pct(agree[40:60])
    def drafted(base, src):
        return sum(((R[base + i]['done'] or {}).get('draft_src', {}).get(src, [0, 0])[0]) for i in range(20))
    dn, ds = drafted(200, 'ngram'), drafted(400, 'suffix')
    mean = lambda v: sum(v) / len(v)
    rows = ['control (draft off, force) mean %.2f min %.2f; ngram window mean %.2f min %.2f drafted %d; suffix window mean %.2f min %.2f drafted %d' % (
        mean(ctl), min(ctl), mean(ng), min(ng), dn, mean(sf), min(sf), ds)]
    open(rc, 'w').write('\n'.join(rows) + '\n')
    ok = mean(ctl) >= 99.9 and dn > 0 and ds > 0
    for v in (ng, sf):
        ok = ok and mean(v) >= mean(ctl) - 2.0 and min(v) >= 90.0
    return ('PASS ' if ok else 'FAIL ') + rows[0]


def doctor(src, dst):
    lines = open(src, errors='replace').read().split('\n')
    out, flipped = [], False
    for l in lines:
        if not flipped and l.startswith('{"id":3,"tok":'):
            d = json.loads(l); d['tok'] += 1; l = json.dumps(d, separators=(',', ':')); flipped = True
        out.append(l)
    open(dst, 'w').write('\n'.join(out))


cmd = sys.argv[1]
args = sys.argv[2:]
if cmd == 'inert_reqs': cmd_inert_reqs(*args)
elif cmd == 'inert': print(cmp_inert(*args))
elif cmd == 'regex_reqs': cmd_regex_reqs(*args)
elif cmd == 'regex': print(cmp_regex(*args))
elif cmd == 'jump_reqs': cmd_jump_reqs(*args)
elif cmd == 'jump': print(cmp_jump(*args))
elif cmd == 'think_reqs': cmd_think_reqs(*args)
elif cmd == 'think': print(cmp_think(*args))
elif cmd == 'ref_reqs': cmd_ref_reqs(*args)
elif cmd == 'draft_reqs': cmd_draft_reqs(*args)
elif cmd == 'draft': print(cmp_draft(*args))
elif cmd == 'doctor': doctor(*args)
PYEOF

# All engine runs of the selected stages go into ONE gpu-wait job (one queue wait, one engine process at a time inside it,
# env and stdin inside the job). addrun LABEL ENGINE REQFILE OUTFILE "ENV K=V ..." appends one run; runjob executes the job.
JOB=$OUT/check-job.sh
echo "#!/usr/bin/env bash" > "$JOB"
echo "cd $ROOT" >> "$JOB"
addrun() {
  echo "env BARO_SERVE=1 BARO_TMAX=16384 $5 $2 < $3 > $4 2> $4.err" >> "$JOB"
}
lib() { "$PY" "$OUT/lib.py" "$@"; }
verdict() { # verdict NAME RESULT_LINE
  local r=$2
  case "$r" in PASS*) pass "$1 ${r#PASS }";; VOID*) unver "$1 ${r}";; *) fail "$1 ${r#FAIL }";; esac
}

if stage selftest; then
  # the inert verdict must fail on a doctored run: flip one id of the base output
  if [ -f "$OUT/inert-base.out" ]; then
    lib doctor "$OUT/inert-base.out" "$OUT/inert-doctored.out"
    r=$(lib inert "$OUT/inert-base.out" "$OUT/inert-doctored.out")
    case "$r" in FAIL*) pass "selftest the inert verdict fails on a doctored run ($r)";; *) fail "selftest the inert verdict did not fail on a doctored run: $r";; esac
  else
    say "selftest: skipped until the inert stage has produced $OUT/inert-base.out (run once with STAGES=\"inert selftest\")"
  fi
fi

NRUNS=0
if stage inert; then
  lib inert_reqs "$OUT/inert.jsonl"
  addrun inert-base "$BASE" "$OUT/inert.jsonl" "$OUT/inert-base.out" ""
  addrun inert-dense "$ENG" "$OUT/inert.jsonl" "$OUT/inert-dense.out" ""
  NRUNS=$((NRUNS + 2))
fi
if stage regex; then
  lib regex_reqs "$OUT/regex.jsonl"
  addrun regex "$ENG" "$OUT/regex.jsonl" "$OUT/regex.out" ""
  NRUNS=$((NRUNS + 1))
fi
if stage jump; then
  lib jump_reqs "$OUT/jump.jsonl"
  addrun jump "$ENG" "$OUT/jump.jsonl" "$OUT/jump.out" ""
  NRUNS=$((NRUNS + 1))
fi
if stage think; then
  lib think_reqs "$OUT/think.jsonl"
  addrun think "$ENG" "$OUT/think.jsonl" "$OUT/think.out" ""
  NRUNS=$((NRUNS + 1))
fi
if stage draft; then
  lib ref_reqs "$OUT/ref.jsonl"
  addrun draft-ref "$ENG" "$OUT/ref.jsonl" "$OUT/ref.out" "BARO_SPEC=0"
  echo "$PY $OUT/lib.py draft_reqs $OUT/ref.out $OUT/draft.jsonl" >> "$JOB"
  addrun draft "$ENG" "$OUT/draft.jsonl" "$OUT/draft.out" "BARO_SPEC=0 BARO_NGRAM=1 BARO_SUFFIX=1"
  NRUNS=$((NRUNS + 2))
fi
if [ "$NRUNS" -gt 0 ]; then
  say "check.sh: $NRUNS engine runs in one gpu-wait job ($JOB)"
  gpu-wait run --shared --vram 16 --mem 14 --timeout 7200 --cwd "$ROOT" --label loop-check -- bash "$JOB"
  cp "$OUT"/*.out "$RC/" 2>/dev/null
fi

if stage unit; then
  ok=1
  for t in test_suffix test_forced test_feat_loop; do
    b=$ROOT/.work/feat/loop/out/$t
    if [ -x "$b" ] && (cd "$ROOT" && timeout 1500 "$b" 2>&1 | tail -3 | tee "$OUT/$t.log" | grep -q '^PASS'); then say "  $t: PASS"; else say "  $t: not PASS (see $OUT/$t.log)"; ok=0; fi
  done
  [ $ok = 1 ] && pass "unit test_suffix, test_forced and test_feat_loop print PASS" || fail "unit tests"
fi
if stage inert; then
  r=$(lib inert "$OUT/inert-base.out" "$OUT/inert-dense.out")
  case "$r" in PASS) pass "inert 20/20 ids and path equal to base 652dcfd";; VOID*) unver "inert $r";; *) fail "inert ${r#FAIL }";; esac
fi
if stage regex; then
  r=$(lib regex "$OUT/regex.out")
  case "$r" in PASS) pass "regex 10/10 replies fullmatch, impossible pattern -> named error";; VOID*) unver "regex $r";; *) fail "regex ${r#FAIL }";; esac
fi
if stage jump; then
  r=$(lib jump "$OUT/jump.out" "$RC/jump-summary.txt")
  verdict "jump_forward agreement >= prereg bar, control run shown, gforced > 0:" "$r"
fi
if stage think; then
  r=$(lib think "$OUT/think.out")
  verdict "think_budget" "$r"
fi
if stage draft; then
  r=$(lib draft "$OUT/draft.out" "$RC/draft-summary.txt")
  verdict "draft ngram and suffix forced agreement >= control:" "$r"
fi
if stage preempt; then
  bash "$ROOT/bench/feat/loop/preempt.sh" "$OUT" "$RC" "$SEQS" "$KQ" && pass "preempt ids equal with and without burst at T=0 and T=0.8, preempted >= 1" || fail "preempt (see $OUT/preempt.log)"
fi

say "check.sh: $FAILS line(s) FAIL or UNVERIFIED"
[ "$FAILS" -eq 0 ]
