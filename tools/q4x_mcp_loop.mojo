"""Qwen4 MCP/plan loop (Mojo).
Modes:
- --servers none --prompt ... : plan mode, one-shot engine generate, clean/log output.
- INIT/LIST/<tool_call> arg or stdio: MCP JSON-RPC emitter mode.
"""

from std.collections import List
from std.os import getenv
from std.pathlib import Path
from std.subprocess import run
from std.sys.arg import argv

from serve.tokenizer import Tokenizer



struct ToolCall(Movable, Copyable):
    var name: String
    var arguments_json: String

    def __init__(out self, name: String, arguments_json: String):
        self.name = name
        self.arguments_json = arguments_json


struct McpClient(Movable):
    var name: String
    var next_id: Int

    def __init__(out self, name: String):
        self.name = name
        self.next_id = 0

    def request_json(mut self, method: String, params_json: String) -> String:
        self.next_id += 1
        return '{"jsonrpc":"2.0","id":' + String(self.next_id) + ',"method":"' + method + '","params":' + params_json + '}'

    def notify_json(self, method: String, params_json: String) -> String:
        return '{"jsonrpc":"2.0","method":"' + method + '","params":' + params_json + '}'

    def tool_call_json(mut self, tool: String, args_json: String) -> String:
        return self.request_json("tools/call", '{"name":"' + tool + '","arguments":' + args_json + '}')


def is_allowed_tool(name: String) -> Bool:
    if name == "codebase-memory" or name == "coios-hub" or name == "amarbaro-devtools":
        return True
    if name == "brain-ask" or name == "sindex" or name == "herd" or name == "shell_allow":
        return True
    if name == "rg" or name == "ls" or name == "sed" or name == "cat" or name == "git_diff_stat":
        return True
    return False


def json_esc(s: String) -> String:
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


def extract_arg(args_json: String, key: String, default: String) -> String:
    var k = "\"" + key + "\""
    var pos = args_json.find(k)
    if pos == -1:
        return default
    var colon = args_json.find(":", pos + k.byte_length())
    if colon == -1:
        return default
    var q1 = args_json.find("\"", colon + 1)
    if q1 == -1:
        return default
    var q2 = args_json.find("\"", q1 + 1)
    if q2 == -1:
        return default
    return String(args_json[byte=q1 + 1:q2])


def exec_capture(cmd: String) -> String:
    try:
        var out = String(run(cmd))
        return "{\"ok\":true,\"exit\":0,\"stdout\":\"" + json_esc(out) + "\"}"
    except e:
        return "{\"ok\":false,\"exit\":1,\"stderr\":\"" + json_esc(String(e)) + "\"}"


def dispatch_tool_call(tc: ToolCall, dry_run: Bool) raises -> String:
    if tc.name == "":
        return "<tool_response>{\"ok\":false,\"error\":\"empty_tool_name\"}</tool_response>"
    if not is_allowed_tool(tc.name):
        return "<tool_response>{\"ok\":false,\"error\":\"blocked_tool\",\"tool\":\"" + tc.name + "\"}</tool_response>"
    if dry_run:
        return "<tool_response>{\"ok\":true,\"dry_run\":true,\"tool\":\"" + tc.name + "\",\"args\":" + tc.arguments_json + "}</tool_response>"
    if tc.name == "coios-hub" or tc.name == "amarbaro-devtools":
        return "<tool_response>{\"ok\":false,\"error\":\"blocked_not_callable_locally\",\"tool\":\"" + tc.name + "\",\"reason\":\"MCP server requires host bridge\"}</tool_response>"
    if tc.name == "rg":
        var q = extract_arg(tc.arguments_json, "q", "")
        var path = extract_arg(tc.arguments_json, "path", ".")
        if q == "":
            return "<tool_response>{\"ok\":false,\"error\":\"missing_q\"}</tool_response>"
        return "<tool_response>" + exec_capture("rg -n \"" + q + "\" " + path + " | head -n 40") + "</tool_response>"
    if tc.name == "ls":
        var path = extract_arg(tc.arguments_json, "path", ".")
        return "<tool_response>" + exec_capture("ls -la " + path + " | head -n 40") + "</tool_response>"
    if tc.name == "git_diff_stat":
        return "<tool_response>" + exec_capture("git diff --stat") + "</tool_response>"
    if tc.name == "cat":
        var path = extract_arg(tc.arguments_json, "path", "")
        if path == "":
            return "<tool_response>{\"ok\":false,\"error\":\"missing_path\"}</tool_response>"
        return "<tool_response>" + exec_capture("head -n 80 " + path) + "</tool_response>"
    if tc.name == "sed":
        var range_arg = extract_arg(tc.arguments_json, "range", "1,40p")
        var path = extract_arg(tc.arguments_json, "path", "")
        if path == "":
            return "<tool_response>{\"ok\":false,\"error\":\"missing_path\"}</tool_response>"
        return "<tool_response>" + exec_capture("sed -n '" + range_arg + "' " + path) + "</tool_response>"
    if tc.name == "brain-ask":
        var q = extract_arg(tc.arguments_json, "q", "")
        return "<tool_response>" + exec_capture("brain-ask --brief \"" + q + "\"") + "</tool_response>"
    if tc.name == "codebase-memory":
        return "<tool_response>" + exec_capture("which codebase-memory-mcp >/dev/null 2>&1 && echo available || echo unavailable") + "</tool_response>"
    return "<tool_response>{\"ok\":false,\"error\":\"unhandled_tool\",\"tool\":\"" + tc.name + "\"}</tool_response>"


def self_test() raises:
    var tc1 = parse_tool_call_json("<tool_call>{\"name\":\"ls\",\"arguments\":{\"path\":\".\"}}</tool_call>")
    if tc1.name != "ls":
        raise Error("FAIL: parse_tool_call_json ls")
    var r_dry = dispatch_tool_call(tc1, True)
    if "\"dry_run\":true" not in r_dry:
        raise Error("FAIL: dry_run")
    var r_live = dispatch_tool_call(tc1, False)
    if "\"exit\":0" not in r_live:
        raise Error("FAIL: live ls")
    var tc_blk = ToolCall("rm_rf", "{}")
    var r_blk = dispatch_tool_call(tc_blk, False)
    if "blocked_tool" not in r_blk:
        raise Error("FAIL: blocked_tool")
    var tc_mcp = ToolCall("coios-hub", "{}")
    var r_mcp = dispatch_tool_call(tc_mcp, False)
    if "blocked_not_callable_locally" not in r_mcp:
        raise Error("FAIL: blocked_not_callable_locally")
    print("PASS q4x_mcp_loop self_test")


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


def read_text(path: String) raises -> String:
    return Path(path).read_text()


def write_text(path: String, text: String) raises:
    Path(path).write_text(text)


def parse_tool_call_json(text: String) -> ToolCall:
    var start = text.find("<tool_call>")
    var end = text.find("</tool_call>")
    var body = String(text)
    if start != -1 and end > start:
        body = String(text[byte=start + 11:end])
    var key = body.find("\"name\"")
    if key == -1:
        return ToolCall("", "{}")
    var colon = body.find(":", key)
    var q1 = body.find("\"", colon + 1)
    var q2 = body.find("\"", q1 + 1)
    if colon == -1 or q1 == -1 or q2 == -1:
        return ToolCall("", "{}")
    var name = String(body[byte=q1 + 1:q2])
    var a = body.find("\"arguments\"")
    var args = "{}"
    if a != -1:
        var b = body.find("{", a)
        if b != -1:
            var depth = 0
            var i = b
            while i < body.byte_length():
                var ch = String(body[byte=i:i+1])
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        args = String(body[byte=b:i+1])
                        break
                i += 1
    return ToolCall(name, args)


def join_ids(ids: List[Int]) -> String:
    var s = String("")
    var i = 0
    while i < len(ids):
        if i > 0:
            s += " "
        s += String(ids[i])
        i += 1
    return s


def parse_ids_line(text: String) -> List[Int]:
    var out = List[Int]()
    var start: Int = 0
    var i: Int = 0
    while i <= text.byte_length():
        if i == text.byte_length() or text.as_bytes()[i] == 10:
            var line = String(text[byte=start:i])
            if line.startswith("ids "):
                var rest = String(line[byte=4:])
                var j: Int = 0
                var ns: Int = 0
                var in_num = False
                while j <= rest.byte_length():
                    var is_space = True
                    if j < rest.byte_length():
                        var b = rest.as_bytes()[j]
                        is_space = b == 32 or b == 9 or b == 13
                    if not is_space and not in_num:
                        ns = j
                        in_num = True
                    if (is_space or j == rest.byte_length()) and in_num:
                        var tok_s = String(rest[byte=ns:j])
                        if tok_s.byte_length() > 0:
                            try:
                                out.append(Int(tok_s))
                            except:
                                pass
                        in_num = False
                    j += 1
                return out^
            start = i + 1
        i += 1
    return out^


def has_format(t: String) -> Bool:
    return t.find("STEP:") != -1 and t.find("FILES:") != -1 and t.find("METRIC:") != -1 and t.find("VERIFY:") != -1


def trim_schema(t: String) -> String:
    if not has_format(t):
        return t
    var kept = List[String]()
    var labels = List[String]()
    labels.append("STEP:")
    labels.append("FILES:")
    labels.append("METRIC:")
    labels.append("VERIFY:")
    var start: Int = 0
    var i: Int = 0
    while i <= t.byte_length():
        if i == t.byte_length() or t.as_bytes()[i] == 10:
            var line = String(String(t[byte=start:i]).strip())
            var is_label = False
            for l in labels:
                if line.startswith(l):
                    is_label = True
                    break
            if is_label:
                kept.append(String(line))
                if len(kept) == 4:
                    break
            start = i + 1
        i += 1
    if len(kept) == 4:
        var out = String("")
        var j = 0
        while j < len(kept):
            if j > 0:
                out += "\n"
            out += kept[j]
            j += 1
        return out
    return t


def main() raises:
    var a = List[String]()
    for i in range(len(argv())):
        a.append(String(argv()[i]))

    # MCP emit mode (backward compat)
    if len(a) >= 2:
        var text = String(a[1])
        if text == "INIT":
            var mcp = McpClient("mcp")
            print(mcp.request_json("initialize", '{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"mojo-baro-q4x","version":"1.0"}}'))
            print(mcp.notify_json("notifications/initialized", "{}"))
            return
        if text == "LIST":
            var mcp = McpClient("mcp")
            print(mcp.request_json("tools/list", "{}"))
            return
        if text.find("<tool_call>") != -1:
            var tc = parse_tool_call_json(text)
            if tc.name == "":
                print("NO_TOOL_CALL")
                return
            var mcp = McpClient("mcp")
            print(mcp.tool_call_json(tc.name, tc.arguments_json))
            return

    var servers = arg_val(a, "--servers", "none")
    if has_flag(a, "--self-test"):
        self_test()
        return
    var dispatch_raw = arg_val(a, "--dispatch", "")
    var dry_run = has_flag(a, "--dry-run")
    if dispatch_raw != "":
        var tc = parse_tool_call_json(dispatch_raw)
        print(dispatch_tool_call(tc, dry_run))
        return
    var prompt = arg_val(a, "--prompt", "")
    var model = arg_val(a, "--model", "/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf")
    var engine = arg_val(a, "--engine", ".work/q4x-35b-dflash")
    var n_tok = Int(arg_val(a, "--n", "512"))
    var prefill = arg_val(a, "--prefill", "")
    var out_clean = arg_val(a, "--out-clean", "")
    var out_log = arg_val(a, "--out-log", "")
    var sys_text = "No MCP tools available. Do not emit tool calls. Answer directly."
    if servers != String("none") and servers != String(""):
        sys_text = "Use only listed MCP tools. No bash."

    # stdio MCP emit loop mode
    if prompt == String(""):
        var mcp = McpClient("mcp")
        print(mcp.request_json("initialize", '{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"mojo-baro-q4x","version":"1.0"}}'))
        print(mcp.notify_json("notifications/initialized", "{}"))
        while True:
            try:
                var line = input()
                if line == "QUIT":
                    break
                if line == "LIST":
                    print(mcp.request_json("tools/list", "{}"))
                    continue
                var tc = parse_tool_call_json(String(line))
                if tc.name != "":
                    print(mcp.tool_call_json(tc.name, tc.arguments_json))
                else:
                    print("NO_TOOL_CALL")
            except:
                break
        return

    # plan/generate mode
    var ctx_path = getenv("QWEN_CONTEXT_FILE", ".work/qwen-context.txt")
    var ctx_prefix = String("")
    try:
        ctx_prefix = read_text(ctx_path)
    except:
        raise Error("FAIL: missing required context file: " + ctx_path)
    if ctx_prefix.byte_length() == 0:
        raise Error("FAIL: empty context file: " + ctx_path)
    print("context_file=" + ctx_path + " bytes=" + String(ctx_prefix.byte_length()))
    comptime NO_THINK = "<think>\n\n</think>\n\n"
    if prefill == String("") and servers == String("none"):
        prefill = "STEP: "
    var full = "<|im_start|>system\n" + ctx_prefix + "\n" + sys_text + "<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + NO_THINK + prefill
    var tok = Tokenizer(model)
    var ids = tok.encode(full)
    var cmd = engine + " " + model + " " + String(n_tok) + " " + join_ids(ids)
    var raw = run(cmd)
    var out_ids = parse_ids_line(raw)
    var decoded = tok.decode(out_ids, False, True)
    var final_text = String(String(prefill + String(decoded)).strip())
    final_text = trim_schema(String(final_text))
    print("QWEN_T1: " + final_text)
    if out_clean != String(""):
        write_text(out_clean, String(final_text))
    if out_log != String(""):
        write_text(out_log, "QWEN_T1: " + String(final_text) + "\n")
