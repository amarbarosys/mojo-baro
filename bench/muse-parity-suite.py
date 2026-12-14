#!/usr/bin/env python3
"""Muse 100%-parity suite: llama.cpp ref (greedy 256) vs mojo plain/dflash, forced + greedy.

Per prompt: forced agreement (teacher-forced argmax vs ref) and greedy prefix-match length.
Output: JSONL rows + summary table. Run under gpu-wait (this script spawns llama-server + engine).
"""
import json, os, re, subprocess, sys, time, urllib.request, pathlib

ROOT = pathlib.Path.cwd()
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".work/muse-glimmer/parity-suite")
OUT.mkdir(parents=True, exist_ok=True)
N = int(os.environ.get("PARITY_N", "256"))
GGUF = "/home/mario/Models/Muse-Glimmer-30B-Esper4-GGUF/ValiantLabs_Muse-Glimmer-30B-Esper4-Q4_K_M.gguf"
LLAMA = "/home/mario/Models/engines/llama.cpp/build/bin/llama-server"
ENGINE = ".work/muse-glimmer/engine"
PORT = 18120

CHAT_PROMPTS = {
    "chat-lsport": "Write a one-line bash command to list listening TCP ports.",
    "chat-capital": "What is the capital of France? Answer briefly.",
    "chat-code": "Write a Python function to reverse a string. Reply with code only.",
}
PLAIN_PROMPTS = {
    "plain-water": "Water boils at a temperature of",
    "plain-fib": "def fibonacci(n):\n    # return the n-th Fibonacci number\n",
    "plain-story": "The old lighthouse keeper had not seen a ship in",
}

def chat_ids(text):
    from jinja2 import Environment
    from tokenizers import Tokenizer
    tmpl = open(".work/muse-glimmer-pack/chat_template.jinja").read()
    env = Environment(); env.globals["strftime_now"] = lambda fmt: "2026-12-14"
    rendered = env.from_string(tmpl).render(
        messages=[{"role": "user", "content": text}],
        add_generation_prompt=True, reasoning_strength="high")
    tok = Tokenizer.from_file(".work/muse-glimmer-pack/tokenizer.json")
    return [200000] + tok.encode(rendered, add_special_tokens=False).ids

def http(path, body=None, timeout=30):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def llama_tokenize(text):
    return http("/tokenize", {"content": text, "add_special": True})["tokens"]

def llama_ref(toks):
    r = http("/completion", {"prompt": toks, "n_predict": N, "temperature": 0.0,
                             "return_tokens": True, "cache_prompt": False}, timeout=300)
    return [int(x) for x in r["tokens"]]

def run_engine(prompt_ids, gen, force_ids=None, dflash=False, tag=""):
    pids = OUT / f"{tag}.prompt.ids"; pids.write_text(" ".join(map(str, prompt_ids)))
    env = dict(os.environ,
        MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT="85",
        BARO_PACK=".work/muse-glimmer-pack", BARO_PROMPT=str(pids), BARO_GEN=str(gen),
        BARO_DFLASH_PACK=".work/muse-dflash2-pack",
        MUSE_DFLASH="1" if dflash else "0")
    if force_ids is not None:
        fids = OUT / f"{tag}.force.ids"; fids.write_text(" ".join(map(str, force_ids)))
        env["BARO_FORCE"] = str(fids)
    log = OUT / f"{tag}.log"
    with open(log, "w") as f:
        subprocess.run([ENGINE], env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
    txt = log.read_text(errors="ignore")
    def ids_after(key):
        m = re.search(rf"{key}: ([0-9\- ]+)", txt)
        return [int(x) for x in m.group(1).split()] if m else []
    gen_s = re.search(r"tok/s_gen: ([0-9.]+)", txt)
    return ids_after("generated"), ids_after("predicted"), float(gen_s.group(1)) if gen_s else 0.0

def mismatches(a, b):
    return [i for i in range(min(len(a), len(b))) if a[i] != b[i]]

def prefix_match(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n

def main():
    prompts = {k: chat_ids(v) for k, v in CHAT_PROMPTS.items()}
    names = list(CHAT_PROMPTS) + list(PLAIN_PROMPTS)
    have_all_refs = all((OUT / f"{n}.ref.ids").exists() for n in names)
    if not have_all_refs:
        srv = subprocess.Popen([LLAMA, "-m", GGUF, "-ngl", "99", "-fa", "on", "-c", "4096",
                                "--host", "127.0.0.1", "--port", str(PORT)],
                               stdout=open(OUT / "llama.log", "w"), stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                try:
                    if http("/health", None, 3).get("status") == "ok": break
                except Exception: time.sleep(1)
            for k, v in PLAIN_PROMPTS.items():
                prompts[k] = llama_tokenize(v)
            for name in names:
                ref = llama_ref(prompts[name])
                (OUT / f"{name}.ref.ids").write_text(" ".join(map(str, ref)))
                (OUT / f"{name}.prompt.ids").write_text(" ".join(map(str, prompts[name])))
        finally:
            srv.terminate()
            try: srv.wait(timeout=10)
            except Exception: srv.kill()
            time.sleep(2)  # VRAM release before mojo engine loads (OOM lesson 2026-12-14)
    else:
        pass
    rows = []
    for name in names:
        toks = prompts[name] if name in CHAT_PROMPTS else [int(x) for x in (OUT / f"{name}.prompt.ids").read_text().split()]
        ref = [int(x) for x in (OUT / f"{name}.ref.ids").read_text().split()]
        row = {"prompt": name, "prompt_len": len(toks), "ref_len": len(ref)}
        for arm, df in [("plain", False), ("dflash", True)]:
            gen_ids, pred_ids, tps = run_engine(toks, N, force_ids=ref, dflash=df, tag=f"{name}-{arm}-forced")
            mm = mismatches(pred_ids[:len(ref)], ref)
            row[f"{arm}_forced"] = f"{len(ref)-len(mm)}/{len(ref)}"
            row[f"{arm}_forced_mm"] = mm[:12]
            gen_ids, _, tps2 = run_engine(toks, N, force_ids=None, dflash=df, tag=f"{name}-{arm}-greedy")
            row[f"{arm}_greedy_prefix"] = prefix_match(gen_ids, ref)
            row[f"{arm}_greedy_tps"] = round(tps2, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    all_forced = all(r["plain_forced"].split("/")[0] == r["plain_forced"].split("/")[1] and
                     r["dflash_forced"].split("/")[0] == r["dflash_forced"].split("/")[1] for r in rows)
    print("ALL_FORCED_100PCT:", all_forced)
    print("ALL_GREEDY_FULL:", all(r["plain_greedy_prefix"] == r["ref_len"] and r["dflash_greedy_prefix"] == r["ref_len"] for r in rows))

if __name__ == "__main__":
    main()
