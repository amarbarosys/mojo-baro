#!/usr/bin/env python3
import json, os, time, urllib.request, urllib.error, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parent
HOLDOUT = ROOT / 'mined' / 'holdout.jsonl'
TRAIN = ROOT / 'mined' / 'train.jsonl'
SFT_TRAIN = ROOT / 'sft_train.jsonl'
LESSONS = ROOT / 'lessons.md'
ROUNDS = ROOT / 'rounds'
URL = os.environ.get('QWEN_URL', 'http://127.0.0.1:8092/v1/chat/completions')
HEALTH = os.environ.get('QWEN_HEALTH', 'http://127.0.0.1:8092/health')
MODEL = os.environ.get('QWEN_MODEL', 'local')
BATCH = int(os.environ.get('SLEEP_BATCH', '10'))
MAX_TOKENS = int(os.environ.get('SLEEP_MAX_TOKENS', '72'))
TIMEOUT = int(os.environ.get('SLEEP_TIMEOUT', '120'))
SLEEP_S = int(os.environ.get('SLEEP_S', '5'))
MAX_ROUNDS = int(os.environ.get('SLEEP_ROUNDS', '0'))
FIELDS = ['CLAIM:', 'EVIDENCE:', 'FIX:', 'CHECK:', 'VERDICT:']

PROMPT_PATH = pathlib.Path(os.environ.get("QWEN_SYSTEM_PROMPT", str(pathlib.Path.home() / "Brain/mojo-baro/qwen4-system-prompt.md")))
BASE_SYSTEM = PROMPT_PATH.read_text().strip() if PROMPT_PATH.exists() else "You are Qwen4 running natively on Mojo-Baro."
_ctx_file = pathlib.Path(os.environ.get("QWEN_CONTEXT_FILE", str(ROOT.parent.parent / ".work" / "qwen-context.txt")))
if _ctx_file.exists():
    BASE_SYSTEM += "\n" + _ctx_file.read_text().strip()

SYSTEM = BASE_SYSTEM + """

Loop output contract (strict):
Reasoning effort is set to off.
Output exactly 5 lines only:
CLAIM: <one line>
EVIDENCE: <value|UNVERIFIED>
FIX: <one line>
CHECK: <must include required token>
VERDICT: PASS|FAIL|UNVERIFIED"""


REQUIRED = {
    'pack': os.environ.get('REQUIRED_PACK', '/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf'),
    'tmax': int(os.environ.get('REQUIRED_TMAX', '16384')),
    'spec': int(os.environ.get('REQUIRED_SPEC', '2')),
    'prefill': int(os.environ.get('REQUIRED_PREFILL', '0')),
    'loop': int(os.environ.get('REQUIRED_LOOP', '1')),
    'loop_depth': int(os.environ.get('REQUIRED_LOOP_DEPTH', '1')),
    'warm': os.environ.get('REQUIRED_WARM', '/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm'),
    'kv_quant': os.environ.get('REQUIRED_KV_QUANT', 'f32'),
}


def _field(d, *names):
    for src in (d, d.get('limits') or {}, d.get('q4x') or {}):
        if isinstance(src, dict):
            for n in names:
                if n in src and src[n] is not None:
                    return src[n]
    return None


def _as_int(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    try:
        return int(str(v))
    except Exception:
        return None


def check_health(d):
    errs = []
    if d.get('engine_state') not in ('idle', 'busy'):
        errs.append(f"engine_state={d.get('engine_state')}")
    if d.get('pack') != REQUIRED['pack']:
        errs.append(f"pack={d.get('pack')}")
    if not d.get('tokenizer'):
        errs.append('tokenizer=false')
    tmax = _field(d, 'tmax')
    if tmax is None:
        errs.append('tmax: missing from /health')
    elif _as_int(tmax) != REQUIRED['tmax']:
        errs.append(f"tmax={tmax}")
    for label, names, want in (
        ('spec', ('spec_k', 'spec'), REQUIRED['spec']),
        ('prefill', ('prefill',), REQUIRED['prefill']),
        ('loop', ('loop', 'loop_mix'), REQUIRED['loop']),
        ('loop_depth', ('loop_depth',), REQUIRED['loop_depth']),
    ):
        v = _field(d, *names)
        if v is None:
            errs.append(f"{label}: missing from /health")
        elif _as_int(v) != want:
            errs.append(f"{label}={v}")
    warm = _field(d, 'warm')
    if warm is None:
        errs.append('warm: missing from /health')
    elif isinstance(warm, str):
        if not warm or not (warm == REQUIRED['warm'] or warm.endswith(pathlib.PurePosixPath(REQUIRED['warm']).name) or REQUIRED['warm'].endswith(warm)):
            errs.append(f"warm={warm}")
    elif warm is not True:
        errs.append(f"warm={warm}")
    kvq = _field(d, 'kv_quant', 'kv')
    if kvq is None:
        errs.append('kv_quant: missing from /health')
    else:
        norm = {'float32': 'f32', '0': 'f32', '1': 'bf16'}.get(str(kvq), str(kvq))
        if norm != REQUIRED['kv_quant']:
            errs.append(f"kv_quant={kvq}")
    return errs


def check_settings():
    with urllib.request.urlopen(HEALTH, timeout=5) as r:
        d = json.loads(r.read().decode())
    errs = check_health(d)
    if errs:
        raise SystemExit('FAIL settings check: ' + '; '.join(errs))
    return d


def wait_server(timeout_s=60):
    t0=time.time(); last=None
    while time.time()-t0 < timeout_s:
        try:
            with urllib.request.urlopen(HEALTH, timeout=3) as r:
                d=json.loads(r.read().decode())
            errs = check_health(d)
            last = errs or d
            if not errs and (d.get('ok') is True or d.get('status') == 'ok'):
                return d
        except Exception as e:
            last = str(e)
        time.sleep(2)
    raise RuntimeError(f"server not ready at {HEALTH} after {timeout_s}s (need full health gate; last={last})")


def is_degenerate(text):
    t = (text or '').strip()
    if len(t) >= 40 and len(set(t.replace('\n', ''))) <= 4:
        return True
    for k in (1, 2, 3, 4, 5, 6, 8, 12):
        if len(t) >= k * 6 and t[:k] * (len(t) // k) == t[:len(t) // k * k]:
            return True
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if len(lines) >= 4 and len(set(lines)) <= 2:
        return True
    return False


def call_model(prompt):
    body = json.dumps({
        'model': MODEL,
        'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
        'temperature': 0,
        'max_tokens': MAX_TOKENS,
        'stop': ['<|im_end|>'],
        'chat_template_kwargs': {'enable_thinking': False},
    }).encode()
    last = None
    meta = {}
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, data=body, headers={'Content-Type': 'application/json'})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            dt = time.time() - t0
            choice = data['choices'][0]
            msg = choice.get('message') or {}
            text = msg.get('content') or choice.get('text') or ''
            # fallback: model may put answer after reasoning
            if not (text or '').strip():
                rc = msg.get('reasoning_content') or ''
                if '</think>' in rc:
                    text = rc.split('</think>')[-1].strip()
                elif rc.strip() and 'CLAIM:' in rc:
                    text = rc.strip()
            usage = data.get('usage') or {}
            meta = {'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'), 'finish': choice.get('finish_reason')}
            if is_degenerate(text):
                return text, dt, 'degenerate', meta
            return text, dt, None, meta
        except urllib.error.HTTPError as e:
            body_txt = ''
            try:
                body_txt = e.read().decode(errors='ignore')[:300]
            except Exception:
                pass
            last = f'HTTP {e.code}: {body_txt}'
            time.sleep(2)
        except Exception as e:
            last = str(e)
            time.sleep(2)
    return '', 0.0, last, meta


def load_lessons(max_chars=180):
    if not LESSONS.exists():
        return ''
    blocks = [b for b in LESSONS.read_text().split('\n## lesson ') if b.strip()]
    for b in reversed(blocks[-8:]):
        for ln in b.strip().splitlines()[1:]:
            if ln.lower().startswith('- fix:'):
                v = ln[6:].strip()[:160]
                if v: return v
    return ''


def save_lesson(case_id, wrong, fix):
    if 'HTTP ' in str(wrong) or 'degenerate' in str(wrong):
        return
    LESSONS.parent.mkdir(parents=True, exist_ok=True)
    prev = LESSONS.read_text() if LESSONS.exists() else ''
    if f'## lesson {case_id} ' in prev and fix[:120] in prev:
        return
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    entry = f"\n## lesson {case_id} {ts}\n- wrong: {wrong[:300]}\n- fix: {fix[:500]}\n"
    LESSONS.write_text((prev + entry).strip() + '\n')


def score(item, text):
    low = (text or '').lower()
    format_ok = all(f.lower() in low for f in FIELDS)
    check_tok = str(item.get('check', '')).strip().lower()
    check_recall = bool(check_tok) and (check_tok in low or (check_tok.split()[:1] and check_tok.split()[0] in low))
    return format_ok, check_recall


def build_prompt(item, lessons):
    check = str(item.get('check', ''))[:100]
    p = ''
    if lessons:
        p += f'Lesson: {lessons[:160]}\n'
    p += ('problem: {problem}\naction: {action}\nresult: {result}\n'
          'CHECK must include: {check}\n'
          'Reply 5 lines now.').format(
        problem=str(item.get('problem', ''))[:140],
        action=str(item.get('action', ''))[:140],
        check=check,
        result=str(item.get('result', ''))[:140],
    )
    return p


def append_sft(item, good_text):
    SFT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        'messages': [
            {'role': 'user', 'content': build_prompt(item, '')},
            {'role': 'assistant', 'content': good_text},
        ]
    }
    with SFT_TRAIN.open('a') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def main():
    ROUNDS.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in HOLDOUT.read_text().splitlines() if l.strip()]
    train_items = [json.loads(l) for l in TRAIN.read_text().splitlines() if l.strip()] if TRAIN.exists() else []
    total = len(items)
    train_total = len(train_items)
    offset = 0
    train_offset = 0
    round_n = 0
    prev = None
    best = None
    settings = wait_server()
    print(f'sleep loop: holdout={total} batch={BATCH} url={URL} tmax={(settings.get("limits") or {}).get("tmax")} pack={settings.get("pack")}', flush=True)
    while True:
        settings = wait_server()
        batch = [items[(offset + i) % total] for i in range(min(BATCH, total))]
        offset = (offset + BATCH) % total
        train_batch = [train_items[(train_offset + i) % train_total] for i in range(min(BATCH, train_total))] if train_total else []
        if train_total:
            train_offset = (train_offset + BATCH) % train_total
        round_n += 1
        rows = []
        lessons = load_lessons()  # freeze per round for stable prefix/cache
        pending_lessons = []
        for phase, phase_batch in (('train', train_batch), ('holdout', batch)):
            for i, item in enumerate(phase_batch):
                prompt = build_prompt(item, lessons)
                text, dt, err, meta = call_model(prompt)
                fmt, rec = score(item, text)
                row = {'i': i, 'id': item.get('id'), 'phase': phase, 'format_ok': fmt, 'check_recall': rec, 'latency_s': round(dt, 3), 'error': err, 'meta': meta, 'output': (text or '')[:800]}
                if phase == 'holdout':
                    rows.append(row)
                elif not fmt or not rec:
                    pending_lessons.append((item.get('id', f'row{i}'), f'fmt={fmt} rec={rec} class=verify', 'Re-derive from the task and copy the CHECK token from the prompt.'))
                else:
                    append_sft(item, text)
                print(f"r{round_n} {phase} {i+1}/{len(phase_batch)} fmt={int(fmt)} rec={int(rec)} {dt:.1f}s pt={row['meta'].get('prompt_tokens')} ct={row['meta'].get('completion_tokens')}", flush=True)
        for cid, wrong, fix in pending_lessons[:3]:  # consolidate once per round (cap churn)
            save_lesson(cid, wrong, fix)
        fmt_rate = sum(r['format_ok'] for r in rows) / len(rows)
        rec_rate = sum(r['check_recall'] for r in rows) / len(rows)
        avg_lat = sum(r['latency_s'] for r in rows) / len(rows)
        errs = sum(1 for r in rows if r['error'])
        scorev = 0.3 * fmt_rate + 0.7 * rec_rate
        delta = None if prev is None else round(scorev - prev, 4)
        prev = scorev
        if best is None or scorev > best:
            best = scorev
        summary = {'round': round_n, 'n': len(rows), 'format_ok_rate': round(fmt_rate, 4), 'check_recall_rate': round(rec_rate, 4), 'avg_latency_s': round(avg_lat, 3), 'errors': errs, 'score': round(scorev, 4), 'delta_vs_prev': delta, 'best_score': round(best, 4)}
        (ROUNDS / f'sleep-round-{round_n:04d}.json').write_text(json.dumps({'summary': summary, 'rows': rows}, ensure_ascii=False, indent=2))
        with (ROOT / 'score.tsv').open('a') as f:
            f.write(f"sleep-{round_n}\t-\t{summary['format_ok_rate']}\t{summary['check_recall_rate']}\t{summary['avg_latency_s']}\t{summary['errors']}\n")
        print('ROUND ' + json.dumps(summary, ensure_ascii=False), flush=True)
        # mojo sleep consolidation (standard): prune/arrow-debloat lesson neuron
        neuron = ROOT / 'qwen_neuron.md'
        lesson = f"round={round_n} score={summary['score']} format={summary['format_ok_rate']} recall={summary['check_recall_rate']} errors={summary['errors']}"
        try:
            subprocess.run(['mojo','run', str(ROOT.parent.parent/'tools/q4x_sleep.mojo'), '--prune', str(neuron), lesson, '12'], cwd=str(ROOT.parent.parent), capture_output=True, text=True, timeout=60)
        except Exception as e:
            print('sleep_prune_warn', e)
        if MAX_ROUNDS > 0 and round_n >= MAX_ROUNDS:
            break
        time.sleep(SLEEP_S)


if __name__ == '__main__':
    main()
