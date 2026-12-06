#!/usr/bin/env python3
"""Real MCP stdio tool-dispatch loop for Qwen4-35B on mojo-baro."""

import json
import re
import subprocess
import sys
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
    for _ in range(256):
        line = proc.stdout.readline()
        if not line:
            return {"error": "MCP EOF"}
        try:
            obj = json.loads(line)
            if obj.get("id") == req_id:
                return obj
        except json.JSONDecodeError:
            continue
    return {"error": "MCP max-line guard exceeded"}


def run_qwen(tok: Tokenizer, prompt: str, n_tok: int = 128) -> str:
    ids = tok.encode(prompt).ids
    res = subprocess.run([ENGINE, MODEL, str(n_tok)] + [str(i) for i in ids], capture_output=True, text=True)
    out_ids = []
    for line in res.stdout.splitlines():
        if line.startswith("ids "):
            out_ids = [int(x) for x in line.split()[1:]]
            break
    return tok.decode(out_ids, skip_special_tokens=False)


def arg_val(flag: str, default: str = "") -> str:
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def main() -> None:
    tok = Tokenizer.from_file(TOK_PATH)
    sys_prompt = Path(SYS_PATH).read_text()
    proc = subprocess.Popen(MCP_CMD, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        mcp_call(proc, 1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "mojo-baro", "version": "1.0"}})
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n")
        proc.stdin.flush()

        user_prompt = arg_val(
            "--prompt",
            "Use `amarbaro-devtools` `go` to open `https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B`, then call `snapshot` to inspect it, and summarize in 1 line.",
        )
        expect_tool = arg_val("--expect-tool", "")
        prompt = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        )
        req_id = 2
        for turn in range(3):
            out = run_qwen(tok, prompt, 96).split("<|im_end|>")[0]
            print(f"QWEN_T{turn+1}:", out)
            m_cmd = re.search(r'"command"\s*:\s*"([^"]+)"', out) or re.search(r'"name"\s*:\s*"([^"]+)"', out)
            m_url = re.search(r'"url"\s*:\s*"([^"]+)"', out)
            if not m_cmd:
                break
            cmd = m_cmd.group(1)
            if cmd == "amarbaro-devtools" and m_url:
                cmd = "go"
            args = {"url": m_url.group(1)} if m_url else {}
            if "--dry-run" in sys.argv:
                print(f"DRY_RUN tool={cmd} args={json.dumps(args)}")
                if expect_tool and cmd != expect_tool:
                    sys.exit(1)
                break
            resp = mcp_call(proc, req_id, "tools/call", {"name": cmd, "arguments": args})
            req_id += 1
            txt = json.dumps(resp.get("result", resp))[:400]
            print(f"MCP_T{turn+1}:", txt)
            prompt += out + f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{txt}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
