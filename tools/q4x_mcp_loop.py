#!/usr/bin/env python3
"""MCP tool-dispatch loop for Qwen4-35B on mojo-baro.

Parity goals: multi-server MCP (tools/list + tools/call), robust <tool_call> JSON parsing,
multi-turn/multi-tool, tool errors surfaced, static system prefix for KV reuse.
"""

from __future__ import annotations

import json
import re
import subprocess
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

TOK_PATH = ".work/front-text/packs/bos/tokenizer.json"
SYS_PATH = "/home/mario/Brain/mojo-baro/qwen4-system-prompt.md"
ENGINE = ".work/q4x-35b-dflash"
MODEL = "/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf"
DEFAULT_SERVERS = {
    "amarbaro-devtools": ["python3", "/home/mario/Projects/tools/amarbaro-devtools/mcp_server.py"],
    "odt-editor": ["/home/mario/Projects/tools/odt-editor/.venv/bin/python", "/home/mario/Projects/tools/odt-editor/mcp_server.py"],
}


@dataclass
class ToolDef:
    server: str
    name: str
    description: str
    schema: dict[str, Any]


class McpClient:
    def __init__(self, name: str, cmd: list[str]):
        self.name = name
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._id = 0

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()

    def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        for _ in range(512):
            line = self.proc.stdout.readline()
            if not line:
                return {"error": f"{self.name}: EOF"}
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("id") == self._id:
                return obj
        return {"error": f"{self.name}: max-line guard exceeded"}

    def notify(self, method: str, params: dict[str, Any]) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()

    def initialize(self) -> None:
        self.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "mojo-baro-q4x", "version": "1.0"}})
        self.notify("notifications/initialized", {})

    def list_tools(self) -> list[dict[str, Any]]:
        r = self.call("tools/list", {})
        return r.get("result", {}).get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.call("tools/call", {"name": name, "arguments": arguments})


def arg_val(flag: str, default: str = "") -> str:
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def has_flag(flag: str) -> bool:
    return flag in sys.argv


def load_servers(names: list[str]) -> dict[str, McpClient]:
    servers: dict[str, McpClient] = {}
    for name in names:
        cmd = DEFAULT_SERVERS.get(name)
        if not cmd:
            print(f"WARN unknown server {name}", file=sys.stderr)
            continue
        c = McpClient(name, cmd)
        c.initialize()
        servers[name] = c
    return servers


def discover_tools(servers: dict[str, McpClient]) -> dict[str, ToolDef]:
    tools: dict[str, ToolDef] = {}
    for sname, client in servers.items():
        for t in client.list_tools():
            name = t.get("name", "")
            if not name:
                continue
            tools[name] = ToolDef(server=sname, name=name, description=t.get("description", ""), schema=t.get("inputSchema", {}))
    return tools


def tool_catalog_text(tools: dict[str, ToolDef]) -> str:
    lines = []
    for name, t in sorted(tools.items()):
        props = t.schema.get("properties", {}) if isinstance(t.schema, dict) else {}
        req = t.schema.get("required", []) if isinstance(t.schema, dict) else []
        args = ", ".join([f"{k}{'*' if k in req else ''}" for k in props.keys()])
        lines.append(f"- {name} ({t.server}) [{args}]")
    return "\n".join(lines)


class EngineSession:
    """Persistent BARO_SERVE session (model loaded once). Falls back to spawn-per-turn if not ready."""

    def __init__(self, engine: str, model: str):
        self.engine = engine
        self.model = model
        self.proc: subprocess.Popen[str] | None = None
        self._id = 0
        self.ready: dict[str, Any] | None = None
        self._start()

    def _start(self) -> None:
        env = os.environ.copy()
        env["BARO_SERVE"] = "1"
        env["BARO_PACK"] = self.model
        env.setdefault("Q4X_TMAX", "16384")
        env.setdefault("Q4X_SPEC", "0")
        env.setdefault("Q4X_WARM", ".work/q4_40.warm")
        env.setdefault("Q4X_WARM_PCT", "95")
        env.setdefault("Q4X_PREFILL", "1")
        env.setdefault("Q4X_CHUNK", "64")
        env.setdefault("Q4X_DEVARG", "1")
        self.proc = subprocess.Popen([self.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        assert self.proc.stdout
        for _ in range(600000):
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("ready"):
                self.ready = obj
                return
        self.close()

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()
        self.proc = None

    def _spawn_generate(self, tok: Tokenizer, prompt: str, n_tok: int) -> str:
        ids = tok.encode(prompt).ids
        res = subprocess.run([self.engine, self.model, str(n_tok)] + [str(i) for i in ids], capture_output=True, text=True)
        out_ids: list[int] = []
        for line in res.stdout.splitlines():
            if line.startswith("ids "):
                out_ids = [int(x) for x in line.split()[1:]]
                break
        return tok.decode(out_ids, skip_special_tokens=False)

    def generate(self, tok: Tokenizer, prompt: str, n_tok: int) -> str:
        if not self.proc or self.proc.poll() is not None or not self.ready:
            return self._spawn_generate(tok, prompt, n_tok)
        self._id += 1
        ids = tok.encode(prompt).ids
        req = {"id": self._id, "prompt": ids, "n": n_tok, "spec": False, "stop": []}
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        out_ids: list[int] = []
        for _ in range(max(64, n_tok * 20)):
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("id") != self._id:
                continue
            if "tok" in obj:
                out_ids.append(int(obj["tok"]))
            if obj.get("done") or "error" in obj:
                if "error" in obj and not out_ids:
                    return f"<error>{obj.get('error')}</error>"
                break
        return tok.decode(out_ids, skip_special_tokens=False)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
        except json.JSONDecodeError:
            pass
    if calls:
        return calls
    # XML-ish function format: <function=name><parameter=k>v</parameter>...
    for block in re.finditer(r"<tool_call>(.*?)</tool_call>", text, flags=re.S):
        body = block.group(1)
        fn = re.search(r"<function=([^>]+)>", body)
        if not fn:
            continue
        args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", body, flags=re.S):
            args[pm.group(1).strip()] = pm.group(2).strip()
        calls.append({"name": fn.group(1).strip(), "arguments": args})
    if calls:
        return calls
    # fallback: loose JSON object with name/arguments
    for m in re.finditer(r"(\{[^{}]*\"name\"\s*:\s*\"[^\"]+\"[^{}]*\})", text, flags=re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
        except json.JSONDecodeError:
            continue
    # last fallback: old command/url shape
    m_cmd = re.search(r'"command"\s*:\s*"([^"]+)"', text) or re.search(r'"name"\s*:\s*"([^"]+)"', text)
    m_url = re.search(r'"url"\s*:\s*"([^"]+)"', text)
    if m_cmd:
        name = m_cmd.group(1)
        args = {"url": m_url.group(1)} if m_url else {}
        if name == "amarbaro-devtools" and m_url:
            name = "go"
        calls.append({"name": name, "arguments": args})
    return calls


def exec_tool(tools: dict[str, ToolDef], servers: dict[str, McpClient], call: dict[str, Any]) -> str:
    name = str(call.get("name", ""))
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        args = {}
    td = tools.get(name)
    if not td:
        return json.dumps({"error": f"unknown tool {name}", "available": list(sorted(tools.keys()))[:20]})
    srv = servers.get(td.server)
    if not srv:
        return json.dumps({"error": f"server not loaded for {name}: {td.server}"})
    resp = srv.call_tool(name, args)
    if "error" in resp and "result" not in resp:
        return json.dumps(resp["error"])
    return json.dumps(resp.get("result", resp), ensure_ascii=False)


def main() -> None:
    tok = Tokenizer.from_file(TOK_PATH)
    base_sys = Path(SYS_PATH).read_text().strip()
    server_names = arg_val("--servers", "amarbaro-devtools,odt-editor").split(",")
    server_names = [s.strip() for s in server_names if s.strip()]
    servers = load_servers(server_names)
    try:
        tools = discover_tools(servers)
        catalog = tool_catalog_text(tools)
        sys_prompt = base_sys + "\n\n## MCP tools\nUse <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>. One tool call per block.\n" + catalog
        user_prompt = arg_val("--prompt", "List available tools briefly, then stop.")
        max_turns = int(arg_val("--turns", "4"))
        n_tok = int(arg_val("--n", "192"))
        dry_run = has_flag("--dry-run")
        expect_tool = arg_val("--expect-tool", "")
        prompt = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        )
        engine = EngineSession(ENGINE, MODEL)
        try:
          for turn in range(max_turns):
            out = engine.generate(tok, prompt, n_tok).split("<|im_end|>")[0]
            print(f"QWEN_T{turn+1}: {out}")
            calls = parse_tool_calls(out)
            if not calls:
                break
            for ci, call in enumerate(calls):
                name = str(call.get("name", ""))
                args = call.get("arguments", {})
                print(f"TOOL_T{turn+1}.{ci+1}: {name} {json.dumps(args, ensure_ascii=False)}")
                if dry_run:
                    if expect_tool and name != expect_tool:
                        sys.exit(1)
                    continue
                result = exec_tool(tools, servers, call)
                print(f"MCP_T{turn+1}.{ci+1}: {result[:600]}")
                prompt += out + f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                out = ""  # only append model text once
                if dry_run:
                    break
            if dry_run:
                break
        finally:
          engine.close()
    finally:
        for c in servers.values():
            c.close()


if __name__ == "__main__":
    main()
