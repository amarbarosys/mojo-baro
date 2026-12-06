#!/usr/bin/env python3
"""Real MCP stdio tool-dispatch loop for Qwen4-35B on mojo-baro."""

import json
import re
import subprocess
from pathlib import Path
from tokenizers import Tokenizer

MCP_CMD = ["python3", "/home/mario/Projects/tools/amarbaro-devtools/mcp_server.py"]
TOK_PATH = ".work/front-text/packs/bos/tokenizer.json"
SYS_PATH = "/home/mario/Brain/mojo-baro/qwen4-system-prompt.md"
ENGINE = ".work/q4x-35b"
MODEL = "/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf"


def mcp_call(proc: subprocess.Popen, req_id: int, method: str, params: dict) -> dict:
    msg = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n"
    proc.stdin.write(msg)
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            return {"error": "MCP EOF"}
        try:
            obj = json.loads(line)
            if obj.get("id") == req_id:
                return obj
        except json.JSONDecodeError:
            continue


def run_qwen(tok: Tokenizer, prompt: str, n_tok: int = 128) -> str:
    ids = tok.encode(prompt).ids
    res = subprocess.run([ENGINE, MODEL, str(n_tok)] + [str(i) for i in ids], capture_output=True, text=True)
    out_ids = []
    for line in res.stdout.splitlines():
        if line.startswith("ids "):
            out_ids = [int(x) for x in line.split()[1:]]
            break
    return tok.decode(out_ids, skip_special_tokens=False)


def main() -> None:
    tok = Tokenizer.from_file(TOK_PATH)
    sys_prompt = Path(SYS_PATH).read_text()
    proc = subprocess.Popen(MCP_CMD, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        mcp_call(proc, 1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "mojo-baro", "version": "1.0"}})
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n")
        proc.stdin.flush()

        prompt = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            "<|im_start|>user\nUse `amarbaro-devtools` `go` to open `https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B`. Emit ONLY the `<tool_call>` JSON.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        )
        out1 = run_qwen(tok, prompt, 96).split("<|im_end|>")[0]
        print("QWEN_CALL:", out1)

        m_url = re.search(r'"url"\s*:\s*"([^"]+)"', out1)
        if m_url:
            resp = mcp_call(proc, 2, "tools/call", {"name": "go", "arguments": {"url": m_url.group(1)}})
            print("MCP_RESULT:", json.dumps(resp.get("result", resp))[:300])
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
