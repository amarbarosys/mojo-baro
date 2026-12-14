#!/usr/bin/env python3
"""One-command Qwen job dispatch per ~/Brain/protocols/qwen-agent/README.md.

Reads settings back from /health, refuses to pile onto a busy engine
(queue > 2), sends temp-0 chat with thinking off, fits prompt+gen into
TMAX, writes the verdict to --out, and on a strict-parse failure appends
a failure-class-only lesson to lessons.md (consolidation). The caller
verifies and applies; qwen designs, the pane implements.
"""
import argparse, json, os, pathlib, sys, time, urllib.request, urllib.error

ROOT = pathlib.Path(__file__).resolve().parent
URL = os.environ.get("QWEN_URL", "http://127.0.0.1:8092/v1/chat/completions")
HEALTH = os.environ.get("QWEN_HEALTH", "http://127.0.0.1:8092/health")
LESSONS = pathlib.Path(os.environ.get("QWEN_LESSONS", str(ROOT / "lessons.md")))
SYSTEM_PATH = pathlib.Path(os.environ.get("QWEN_SYSTEM_PROMPT", str(pathlib.Path.home() / "Brain" / "mojo-baro" / "qwen4-system-prompt.md")))


def lesson(cls: str) -> None:
    prev = LESSONS.read_text() if LESSONS.exists() else ""
    entry = f"\n## lesson qwen_ask {time.strftime('%Y-%m-%d %H:%M:%S')}\n- failure_class: {cls}\n"
    if entry.strip() not in prev:
        LESSONS.write_text(prev + entry)
    print(f"FAIL {cls}: lesson appended to {LESSONS}", file=sys.stderr)


def get_health() -> dict:
    with urllib.request.urlopen(HEALTH, timeout=10) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="task text, or @file to read it")
    ap.add_argument("--out", required=True, help="verdict output path")
    ap.add_argument("--json", action="store_true", help="require exactly one JSON object back")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--wait-queue", type=int, default=0, help="seconds to wait for a free engine")
    args = ap.parse_args()

    try:
        h = get_health()
    except Exception as e:
        lesson("serve_unreachable")
        print(f"FAIL health: {e}", file=sys.stderr)
        return 2
    lim = h.get("limits") or {}
    tmax = int(lim.get("tmax", 16384))
    deadline = time.time() + args.wait_queue
    while h.get("queue", 0) > 2 or h.get("engine_state") not in ("idle", "busy"):
        if time.time() > deadline:
            print(f"FAIL queue busy: state={h.get('engine_state')} queue={h.get('queue')}", file=sys.stderr)
            return 2
        time.sleep(5)
        h = get_health()
        lim = h.get("limits") or {}
        tmax = int(lim.get("tmax", 16384))
    print(f"read-back: tmax={lim.get('tmax')} spec_k={lim.get('spec_k')} loop={lim.get('loop')} "
          f"prefill={lim.get('prefill')} kv={lim.get('kv_quant')} warm={lim.get('warm')}", file=sys.stderr)

    task = args.task
    if task.startswith("@"):
        task = pathlib.Path(task[1:]).read_text()
    if args.json:
        system = "You are Qwen4 running natively on Mojo-Baro. Reply with exactly one JSON object, no fences, no think tags, no repetition. If unsure, put UNVERIFIED in the JSON."
    else:
        system = SYSTEM_PATH.read_text().strip() if SYSTEM_PATH.exists() else "You are Qwen4 running natively on Mojo-Baro."
    est_prompt_tokens = (len(system) + len(task)) // 4
    max_tokens = args.max_tokens
    if est_prompt_tokens + max_tokens > tmax - 256:
        max_tokens = max(512, tmax - 256 - est_prompt_tokens)
        print(f"WARN token budget clamped to {max_tokens} (prompt ~{est_prompt_tokens})", file=sys.stderr)
    body = json.dumps({
        "model": os.environ.get("QWEN_MODEL", "local"),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": task}],
        "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1500) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="ignore")[:300]
        cls = "degenerate_output" if e.code == 502 else "http_error"
        pathlib.Path(args.out).write_text(f"HTTP {e.code}: {msg}")
        lesson(cls)
        print(f"FAIL http {e.code}: {msg}", file=sys.stderr)
        return 1
    text = out["choices"][0]["message"]["content"]
    pathlib.Path(args.out).write_text(text)
    if args.json:
        try:
            d, idx = json.JSONDecoder().raw_decode(text.strip())
            if text.strip()[idx:].strip() or "</think>" in text:
                raise ValueError("trailing data or think tags")
        except Exception:
            lesson("format_violation")
            return 1
        print("PASS strict-parse", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
