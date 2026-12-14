#!/usr/bin/env python3
"""Minimal MCP stdio server for brain-net."""
from __future__ import annotations
import json, sys, os, subprocess, pathlib

BN = str(pathlib.Path(__file__).with_name("brain-net"))
ROOT = os.environ.get("BRAIN_NET_ROOT", str(pathlib.Path.home()/".brain-net"))

TOOLS = [
  {"name":"brainnet_doctor","description":"Health/readiness of brain-net root","inputSchema":{"type":"object","properties":{}}},
  {"name":"brainnet_state","description":"Read brain-net projected state (awareness)","inputSchema":{"type":"object","properties":{}}},
  {"name":"brainnet_who","description":"List active regions/agents","inputSchema":{"type":"object","properties":{}}},
  {"name":"brainnet_emit","description":"Emit a brain-net signal","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"kind":{"type":"string"},"topic":{"type":"string"},"text":{"type":"string"},"ref":{"type":"string"},"to":{"type":"string"},"weight":{"type":"number"},"ttl":{"type":"number"}},"required":["agent","kind","topic"]}},
  {"name":"brainnet_claim","description":"Claim a topic","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"topic":{"type":"string"},"ttl":{"type":"number"},"text":{"type":"string"}},"required":["agent","topic"]}},
  {"name":"brainnet_release","description":"Release a claim","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"topic":{"type":"string"},"ref":{"type":"string"}},"required":["agent","topic"]}},
  {"name":"brainnet_propose","description":"Propose signed neuron bundle for review","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"net":{"type":"string"},"secret":{"type":"string"},"n":{"type":"number"},"file":{"type":"string"}},"required":["agent","net","secret"]}},
  {"name":"brainnet_review","description":"Review/approve/reject neuron proposal","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"id":{"type":"string"},"decision":{"type":"string"},"reason":{"type":"string"},"net":{"type":"string"},"secret":{"type":"string"},"quorum":{"type":"number"}},"required":["agent","id","decision","net","secret"]}},
  {"name":"brainnet_merge","description":"Merge approved neuron proposal into main network","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"id":{"type":"string"},"net":{"type":"string"},"secret":{"type":"string"},"quorum":{"type":"number"}},"required":["agent","id","net","secret"]}},
  {"name":"brainnet_status","description":"Show neuron proposal status/list","inputSchema":{"type":"object","properties":{"id":{"type":"string"},"n":{"type":"number"}}}},
  {"name":"brainnet_chain_verify","description":"Verify merge hash chain","inputSchema":{"type":"object","properties":{}}},
  {"name":"brainnet_sync","description":"Push then pull signed neuron bundles over HTTPS relay","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"url":{"type":"string"},"net":{"type":"string"},"secret":{"type":"string"},"since":{"type":"string"},"limit":{"type":"number"},"insecure":{"type":"boolean"}},"required":["agent","url","net","secret"]}},
]

def run_cmd(args):
    env = os.environ.copy(); env["BRAIN_NET_ROOT"]=ROOT
    p = subprocess.run([BN]+args, capture_output=True, text=True, env=env)
    out = (p.stdout or p.stderr or "").strip()
    return out, p.returncode

def call(name, a):
    if name=="brainnet_doctor": return run_cmd(["doctor"])
    if name=="brainnet_state": return run_cmd(["state"])
    if name=="brainnet_who": return run_cmd(["who"])
    if name=="brainnet_emit":
        cmd=["emit","--agent",a["agent"],"--kind",a["kind"],"--topic",a["topic"],"--text",a.get("text",""),"--ref",a.get("ref",""),"--to",a.get("to","broadcast"),"--weight",str(a.get("weight",1)),"--ttl",str(int(a.get("ttl",600)))]
        return run_cmd(cmd)
    if name=="brainnet_claim":
        return run_cmd(["claim","--agent",a["agent"],"--topic",a["topic"],"--ttl",str(int(a.get("ttl",600))),"--text",a.get("text","")])
    if name=="brainnet_release":
        return run_cmd(["release","--agent",a["agent"],"--topic",a["topic"],"--ref",a.get("ref","")])
    if name=="brainnet_propose":
        cmd=["propose-neurons","--agent",a["agent"],"--net",a["net"],"--secret",a["secret"],"-n",str(int(a.get("n",200)))]
        if a.get("file"): cmd+=["--file",a["file"]]
        return run_cmd(cmd)
    if name=="brainnet_review":
        return run_cmd(["review-neuron","--agent",a["agent"],"--id",a["id"],"--decision",a["decision"],"--reason",a.get("reason",""),"--net",a["net"],"--secret",a["secret"],"--quorum",str(int(a.get("quorum",1)))])
    if name=="brainnet_merge":
        return run_cmd(["merge-neuron","--agent",a["agent"],"--id",a["id"],"--net",a["net"],"--secret",a["secret"],"--quorum",str(int(a.get("quorum",1)))])
    if name=="brainnet_status":
        cmd=["neuron-status","-n",str(int(a.get("n",20)))]
        if a.get("id"): cmd+=["--id",a["id"]]
        return run_cmd(cmd)
    if name=="brainnet_chain_verify":
        return run_cmd(["chain-verify"])
    if name=="brainnet_sync":
        cmd=["sync","--agent",a["agent"],"--url",a["url"],"--net",a["net"],"--secret",a["secret"],"--since",a.get("since",""),"--limit",str(int(a.get("limit",200)))]
        if a.get("insecure"): cmd+=["--insecure"]
        return run_cmd(cmd)
    return (json.dumps({"ok":False,"error":"unknown_tool","name":name}), 2)

def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n"); sys.stdout.flush()

def main():
    for line in sys.stdin:
        line=line.strip()
        if not line: continue
        try: msg=json.loads(line)
        except Exception: continue
        mid = msg.get("id")
        method = msg.get("method")
        if method == "initialize":
            send({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"brain-net","version":"0.3.0"}}})
        elif method == "notifications/initialized":
            pass
        elif method == "tools/list":
            send({"jsonrpc":"2.0","id":mid,"result":{"tools":TOOLS}})
        elif method == "tools/call":
            p = msg.get("params",{})
            name=p.get("name"); args=p.get("arguments") or {}
            out, rc = call(name,args)
            send({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":out}],"isError": rc!=0}})
        elif mid is not None:
            send({"jsonrpc":"2.0","id":mid,"error":{"code":-32601,"message":"method not found"}})

if __name__ == "__main__":
    main()
