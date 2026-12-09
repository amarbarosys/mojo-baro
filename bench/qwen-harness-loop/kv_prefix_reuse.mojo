from std.collections import List
from std.os import getenv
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


def build_stable_prefix_payload(frozen_ctx: String, system_rules: String, user_turn: String, max_tokens: Int) -> String:
    # Frozen context + system_rules stay byte-identical across turns so KV prefix cache hits.
    var sys_msg = frozen_ctx + "\n" + system_rules
    return (
        "{\"model\":\"qwen4\",\"messages\":["
        + "{\"role\":\"system\",\"content\":\""
        + json_escape(sys_msg)
        + "\"},"
        + "{\"role\":\"user\",\"content\":\""
        + json_escape(user_turn)
        + "\"}"
        + "],\"max_tokens\":"
        + String(max_tokens)
        + ",\"temperature\":0.0,\"enable_thinking\":false}"
    )


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)


def self_test() raises:
    var p1 = build_stable_prefix_payload("[QWEN-CONTEXT]", "Mojo-first.", "turn 1", 128)
    var p2 = build_stable_prefix_payload("[QWEN-CONTEXT]", "Mojo-first.", "turn 2", 128)
    expect("\"role\":\"system\"" in p1, "system role")
    expect("turn 1" in p1 and "turn 2" in p2, "user turns")
    # Verify identical prefix up to user turn
    var idx1 = p1.find("\"role\":\"user\"")
    var idx2 = p2.find("\"role\":\"user\"")
    expect(idx1 == idx2 and idx1 > 0, "stable prefix length")
    print("PASS kv_prefix_reuse self_test")


def main() raises:
    var args = List[String]()
    for i in range(len(argv())):
        args.append(String(argv()[i]))
    if has_flag(args, "--help"):
        print("usage: kv-prefix-reuse [--context-file PATH] [--prompt TEXT] [--max-tokens 128] [--self-test]")
        return
    if has_flag(args, "--self-test"):
        self_test()
        return

    var ctx_file = arg_val(args, "--context-file", getenv("QWEN_CONTEXT_FILE", ".work/qwen-context.txt"))
    var user_turn = arg_val(args, "--prompt", "Reply with OK.")
    var max_tokens = Int(atol(arg_val(args, "--max-tokens", "128")))
    var frozen_ctx = Path(ctx_file).read_text()
    print(build_stable_prefix_payload(frozen_ctx, "Mojo-first. Verify with real commands.", user_turn, max_tokens))
