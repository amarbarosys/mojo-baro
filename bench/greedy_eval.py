#!/usr/bin/env python3
"""
greedy_eval.py — generate_until benchmark runner for q4x-35b baro-serve (greedy-only).

Calls POST /v1/completions with ONLY {prompt, max_tokens, temperature=0, model} to
match the q4x engine contract (no sampling/penalty fields -> no HTTP 400).
Records request/response/latency/tokens to JSONL and computes task metrics
(exact/flexible where defined) from the task's own generation_kwargs/filters without
modifying benchmark data.

Designed per exam-speed plan (w14W:p9 worker): persistent server, per-task
max_gen_toks cap (quality-neutral when >= benchmark norm), --limit smoke runs,
raw jsonl + summary saved under experiments/2026-12-08-exam/.

Usage:
  greedy_eval.py \
    --tasks TASKS_JSONL \
    [--max-gen-toks TASK:MAX]... \
    [--limit N] \
    [--base-url http://127.0.0.1:8092/v1/completions] \
    [--model qwen4-35b] \
    [--out RAW.jsonl] [--summary SUMMARY.json]

Tasks JSONL: one JSON object per line with fields:
  prompt          (str, required) rendered prompt (few-shot + question)
  task            (str)   task name for metric grouping
  max_gen_toks    (int)   override max tokens for this task (falls back to --default-max-gen-toks)
  until           (list)  stop sequences
  strict_regex    (str)   regex for strict extraction (take_first)
  extract_regex   (str)   regex for flexible extraction (group_select -1)
  answer          (str)   reference answer for exact match
  fewshot         (int)   number of fewshot shots (metadata only)

Example task line:
  {"task":"gsm8k","prompt":"Question: Janet... Answer:","max_gen_toks":256,
   "until":["Question:","<|end|>"],"strict_regex":"#### (\\-?[0-9\\.\\,]+)","answer":"#### 42"}
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="greedy_eval: generate_until runner for q4x-35b baro-serve")
    p.add_argument("--tasks", required=True, help="tasks JSONL (one task per line)")
    p.add_argument(
        "--max-gen-toks",
        action="append",
        default=[],
        help="per-task max tokens TASK:MAX (repeatable, overrides task field)",
    )
    p.add_argument(
        "--default-max-gen-toks",
        type=int,
        default=256,
        help="default max_gen_toks when task field absent (default 256)",
    )
    p.add_argument("--limit", type=int, default=None, help="only run first N tasks (smoke)")
    p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8092/v1/completions",
        help="baro-serve /v1/completions URL",
    )
    p.add_argument("--model", default="qwen4-35b", help="model name sent to server")
    p.add_argument("--out", required=True, help="raw results JSONL path")
    p.add_argument("--summary", required=True, help="summary JSON path")
    p.add_argument(
        "--timeout", type=float, default=120.0, help="per-request timeout seconds"
    )
    return p.parse_args(argv)


def parse_max_gen_toks_override(pairs):
    out = {}
    for pair in pairs:
        if ":" not in pair:
            raise SystemExit(f"--max-gen-toks must be TASK:MAX, got {pair!r}")
        task, val = pair.split(":", 1)
        out[task.strip()] = int(val)
    return out


def load_tasks(path, limit=None):
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def extract_first(text, regex):
    """take_first extraction: return first regex capture group (or whole match)."""
    if not regex:
        return None
    m = re.search(regex, text)
    if m is None:
        return None
    return m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)


def extract_group_minus1(text, regex):
    """flexible-extract: group_select -1 => last match capture group (or whole match)."""
    if not regex:
        return None
    matches = list(re.finditer(regex, text))
    if not matches:
        return None
    m = matches[-1]
    return m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)


def strict_match(text, answer, regexes_to_ignore=None):
    """exact_match strict: normalize answer regex then take_first, compare to text prefix."""
    if regexes_to_ignore:
        for r in regexes_to_ignore:
            answer = re.sub(r, "", answer)
    answer = answer.strip()
    extracted = extract_first(text, answer) if answer else None
    # benchmark compares extracted numeric content; here compare normalized equality
    if extracted is None:
        return False
    return extracted.strip() == answer


def call_completions(base_url, model, prompt, max_tokens, temperature=0.0, timeout=120.0):
    """Single greedy /v1/completions call. Returns (resp_json, latency_s, http_status, err)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8")
            latency = time.perf_counter() - t0
            return json.loads(raw), latency, r.status, None
    except urllib.error.HTTPError as e:
        latency = time.perf_counter() - t0
        try:
            body = e.read().decode("utf-8")
        except Exception:
            body = ""
        return None, latency, e.code, body
    except Exception as e:
        latency = time.perf_counter() - t0
        return None, latency, None, repr(e)


def is_degenerate(text, token_ids=None):
    if token_ids:
        # token-id loop (e.g. 0,248320,248320,...)
        if len(token_ids) >= 16:
            tail = token_ids[-16:]
            if len(set(tail)) <= 2:
                return True
    t = (text or "").strip()
    if len(t) >= 32:
        # same short char repeated
        uniq = set(t.replace("\n","").replace(" ",""))
        if len(uniq) <= 2:
            return True
        # repeated chunk
        for k in (1,2,3,4,8):
            if len(t) >= k*8 and t[:k]* (len(t)//k) == t[:len(t)//k*k]:
                return True
    return False


def main(argv=None):
    args = parse_args(argv)
    overrides = parse_max_gen_toks_override(args.max_gen_toks)
    tasks = load_tasks(args.tasks, limit=args.limit)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path = Path(args.summary)
    sum_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    per_task = {}  # task -> dict(correct, total, latencies, toks)

    with open(out_path, "w", encoding="utf-8") as out:
        for i, task in enumerate(tasks):
            tname = task.get("task", f"task_{i}")
            max_tok = overrides.get(
                tname, task.get("max_gen_toks", args.default_max_gen_toks)
            )
            until = task.get("until", [])
            resp, latency, status, err = call_completions(
                args.base_url,
                args.model,
                task["prompt"],
                max_tok,
                temperature=0.0,
                timeout=args.timeout,
            )

            generated = ""
            tokens = None
            finish = None
            token_ids = []
            if resp is not None:
                choices = resp.get("choices", [])
                if choices:
                    generated = choices[0].get("text", "") or ""
                    finish = choices[0].get("finish_reason")
                    token_ids = choices[0].get("tokens") or []
                usage = resp.get("usage", {}) or {}
                tokens = usage.get("completion_tokens")
                timings = resp.get("timings", {}) or {}

            # metrics
            strict_ok = None
            flexible_ok = None
            answer = task.get("answer")
            if answer is not None:
                strict_regex = task.get("strict_regex")
                if strict_regex:
                    extracted = extract_first(generated, strict_regex)
                    strict_ok = extracted is not None and extracted.strip() == answer.strip()
                else:
                    # default exact: normalized equality of full generation vs answer
                    strict_ok = generated.strip() == answer.strip()
                flex_regex = task.get("extract_regex")
                if flex_regex:
                    extracted = extract_group_minus1(generated, flex_regex)
                    flexible_ok = (
                        extracted is not None and extracted.strip() == answer.strip()
                    )

            degenerate = is_degenerate(generated, token_ids)
            rec = {
                "index": i,
                "task": tname,
                "prompt": task["prompt"],
                "max_gen_toks": max_tok,
                "until": until,
                "request": {
                    "model": args.model,
                    "prompt": task["prompt"],
                    "max_tokens": max_tok,
                    "temperature": 0.0,
                },
                "response": resp,
                "generated": generated,
                "latency_s": round(latency, 4),
                "http_status": status,
                "error": err,
                "finish_reason": finish,
                "completion_tokens": tokens,
                "degenerate": degenerate,
                "strict_match": strict_ok,
                "flexible_match": flexible_ok,
                "answer": answer,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

            agg = per_task.setdefault(
                tname, {"correct": 0, "flexible_correct": 0, "total": 0,
                        "degenerate": 0, "latencies": [], "tokens": []}
            )
            agg["total"] += 1
            if degenerate:
                agg["degenerate"] += 1
            agg["latencies"].append(latency)
            if tokens is not None:
                try:
                    agg["tokens"].append(float(tokens))
                except (TypeError, ValueError):
                    pass
            if strict_ok is True:
                agg["correct"] += 1
            if flexible_ok is True:
                agg["flexible_correct"] += 1

            print(
                f"[{i+1}/{len(tasks)}] {tname} status={status} "
                f"lat={latency:.2f}s strict={strict_ok} flex={flexible_ok} "
                f"gen={generated!r}",
                flush=True,
            )

    # summary
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "num_tasks": len(tasks),
        "limit": args.limit,
        "out": str(out_path),
        "tasks": {},
    }
    overall_correct = 0
    overall_total = 0
    overall_flex = 0
    for tname, agg in per_task.items():
        total = agg["total"]
        correct = agg["correct"]
        flex = agg["flexible_correct"]
        lat = agg["latencies"]
        toks = agg["tokens"]
        deg = agg.get("degenerate", 0)
        summary["tasks"][tname] = {
            "total": total,
            "degenerate": deg,
            "degenerate_rate": round(deg / total, 6) if total else None,
            "strict_accuracy": (correct / total) if total else None,
            "flexible_accuracy": (flex / total) if total else None,
            "mean_latency_s": round(sum(lat) / len(lat), 4) if lat else None,
            "median_latency_s": round(sorted(lat)[len(lat) // 2], 4) if lat else None,
            "mean_completion_tokens": round(sum(toks) / len(toks), 2) if toks else None,
        }
        overall_correct += correct
        overall_flex += flex
        overall_total += total
    overall_deg = sum(a.get("degenerate",0) for a in per_task.values())
    summary["overall"] = {
        "strict_accuracy": (overall_correct / overall_total) if overall_total else None,
        "flexible_accuracy": (overall_flex / overall_total) if overall_total else None,
        "degenerate": overall_deg,
        "total": overall_total,
    }

    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"DONE: {overall_total} tasks, strict={summary['overall']['strict_accuracy']}, "
        f"flexible={summary['overall']['flexible_accuracy']}, "
        f"raw={out_path}, summary={sum_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
