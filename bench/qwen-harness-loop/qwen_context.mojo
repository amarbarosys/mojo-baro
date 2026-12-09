from std.collections import List
from std.pathlib import Path
from std.sys.arg import argv


def arg_val(args: List[String], flag: String, default: String) -> String:
    var i = 0
    while i < len(args):
        if args[i] == flag and i + 1 < len(args):
            return String(args[i + 1])
        i += 1
    return default


def has_flag(args: List[String], flag: String) -> Bool:
    for a in args:
        if a == flag:
            return True
    return False


def lower(s: String) -> String:
    var out = String("")
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c >= UInt8(65) and c <= UInt8(90):
            out += chr(Int(c + UInt8(32)))
        else:
            out += chr(Int(c))
    return out^


def contains_any(hay: String, needles: List[String]) -> Bool:
    for i in range(len(needles)):
        if needles[i] in hay:
            return True
    return False


def append_unique(mut dst: List[String], item: String):
    for i in range(len(dst)):
        if dst[i] == item:
            return
    dst.append(item)


def join_csv(items: List[String]) -> String:
    var out = String("")
    for i in range(len(items)):
        if i > 0:
            out += ", "
        out += items[i]
    return out^


def json_escape(s: String) -> String:
    var out = String("")
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(34):
            out += "\\\""
        elif c == UInt8(92):
            out += "\\\\"
        elif c == UInt8(10):
            out += "\\n"
        elif c == UInt8(13):
            out += "\\r"
        elif c == UInt8(9):
            out += "\\t"
        else:
            out += chr(Int(c))
    return out^


def resolve_skills(prompt: String, mode: String) -> List[String]:
    var p = lower(prompt)
    var skills = List[String]()

    if "gpu" in p or "wavewait" in p:
        append_unique(skills, "gpu-kernels")
        append_unique(skills, "wavewait")
        append_unique(skills, "bench-gates")
    if "bench" in p or "perf" in p or "parity" in p or mode == "bench":
        append_unique(skills, "bench-gates")
    if "model" in p or "serve" in p or "gguf" in p:
        append_unique(skills, "model-bringup")
    if "graph" in p or "codebase" in p:
        append_unique(skills, "codebase-memory")
    if "web" in p or "browser" in p:
        append_unique(skills, "amarbaro-devtools")
    if "mojo" in p or mode == "code" or mode == "rewrite":
        append_unique(skills, "mojo-dev")
    if "loop" in p or mode == "harness":
        append_unique(skills, "method")
        append_unique(skills, "qwen-loops")

    if len(skills) == 0:
        append_unique(skills, "method")
        append_unique(skills, "mojo-dev")
    return skills^


def resolve_tools(prompt: String) -> List[String]:
    var p = lower(prompt)
    var tools = List[String]()
    append_unique(tools, "codebase-memory MCP (graph-first)")
    append_unique(tools, "coios-hub")
    if "web" in p or "browser" in p:
        append_unique(tools, "amarbaro-devtools")
    if "brain" in p or "lesson" in p or "sindex" in p or "recall" in p:
        append_unique(tools, "brain-ask")
        append_unique(tools, "sindex")
    if "herd" in p or "pane" in p or "worker" in p:
        append_unique(tools, "herd")
    return tools^


def build_context(prompt: String, mode: String) -> String:
    var skills = resolve_skills(prompt, mode)
    var tools = resolve_tools(prompt)
    var skills_str = join_csv(skills)
    var tools_str = join_csv(tools)

    # Stable prefix first for KV cache reuse; dynamic skills/tools at tail.
    var out = String("[QWEN-CONTEXT]\n")
    out += "Rules: Mojo-first (no new Python); verify with real commands; no reminders needed.\n"
    out += "Settings: use bench/qwen-harness-loop/serve_champion.sh + .work/qwen-settings (tmax=16384, no Q4X_NOSYNC=1, no Q4X_PREFILL=1+Q4X_SPEC>0).\n"
    out += "Mode: " + mode + "\n"
    out += "Skills: " + skills_str + "\n"
    out += "Tools/MCP: " + tools_str + "\n"
    out += "[/QWEN-CONTEXT]"
    return out^


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)


def self_test() raises:
    var s1 = resolve_skills("debug gpu kernel perf with wavewait", "auto")
    var csv1 = join_csv(s1)
    expect("gpu-kernels" in csv1, "gpu-kernels")
    expect("wavewait" in csv1, "wavewait")
    expect("bench-gates" in csv1, "bench-gates")

    var s2 = resolve_skills("serve gguf model", "auto")
    expect("model-bringup" in join_csv(s2), "model-bringup")

    var s3 = resolve_skills("check codebase graph and browser", "auto")
    var csv3 = join_csv(s3)
    expect("codebase-memory" in csv3, "codebase-memory")
    expect("amarbaro-devtools" in csv3, "amarbaro-devtools")

    var ctx = build_context("debug gpu kernel perf with wavewait", "auto")
    expect("Mojo-first" in ctx, "mojo-first rule")
    expect("serve_champion.sh" in ctx, "serve_champion rule")
    expect("no reminders needed" in ctx, "no reminders needed")
    expect("codebase-memory MCP" in ctx, "mcp tool")
    print("PASS qwen_context self_test")


def main() raises:
    var args = List[String]()
    for i in range(len(argv())):
        args.append(String(argv()[i]))
    if has_flag(args, "--self-test"):
        self_test()
        return

    var prompt = String(arg_val(args, "--prompt", ""))
    var prompt_file = String(arg_val(args, "--prompt-file", ""))
    var mode = String(arg_val(args, "--mode", "auto"))
    var fmt = String(arg_val(args, "--format", "text"))
    if prompt_file != "" and prompt == "":
        prompt = Path(prompt_file).read_text()

    var ctx = build_context(prompt, mode)
    if fmt == "json":
        var skills = join_csv(resolve_skills(prompt, mode))
        print(
            "{\"mode\":\""
            + json_escape(mode)
            + "\",\"skills\":\""
            + json_escape(skills)
            + "\",\"context\":\""
            + json_escape(ctx)
            + "\"}"
        )
    else:
        print(ctx)
