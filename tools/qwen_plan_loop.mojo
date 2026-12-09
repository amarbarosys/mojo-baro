"""Standard Qwen plan loop (Mojo). Runs q4x engine one-shot per pass, writes clean+log."""

from std.collections import List
from std.os import getenv
from std.pathlib import Path
from std.subprocess import run
from std.sys.arg import argv

from serve.tokenizer import Tokenizer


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


def is_degenerate(t: String) -> Bool:
    if t.byte_length() < 30:
        return True
    var lines = List[String]()
    var start: Int = 0
    var i: Int = 0
    while i <= t.byte_length():
        if i == t.byte_length() or t.as_bytes()[i] == UInt8(10):
            var line = String(String(t[byte=start:i]).strip())
            if line.byte_length() > 0:
                lines.append(line)
            start = i + 1
        i += 1
    if len(lines) >= 8:
        var uniq = 0
        var j = 0
        while j < len(lines):
            var seen = False
            var k = 0
            while k < j:
                if lines[k] == lines[j]:
                    seen = True
                    break
                k += 1
            if not seen:
                uniq += 1
            j += 1
        if Float64(uniq) / Float64(len(lines)) < 0.35:
            return True
    var words = List[String]()
    var ws: Int = 0
    i = 0
    while i <= t.byte_length():
        var ch = UInt8(32)
        if i < t.byte_length():
            ch = t.as_bytes()[i]
        var is_space = ch == 32 or ch == 10 or ch == 9 or ch == 13
        if is_space or i == t.byte_length():
            if i > ws:
                words.append(String(t[byte=ws:i]))
            ws = i + 1
        i += 1
    if len(words) > 60:
        var chunk = String("")
        var c = 0
        while c < 8 and c < len(words):
            if c > 0:
                chunk += " "
            chunk += words[c]
            c += 1
        var count = 0
        var pos: Int = 0
        while True:
            var found = t.find(chunk, pos)
            if found == -1:
                break
            count += 1
            pos = found + 1
            if count > 3:
                return True
    return False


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


def main() raises:
    var a = List[String]()
    for i in range(len(argv())):
        a.append(String(argv()[i]))
    var prompt_file = arg_val(a, "--prompt-file", "")
    var out_dir = arg_val(a, "--out-dir", ".work/qwen4-lever1-fixed")
    var model = arg_val(a, "--model", "/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf")
    var engine = arg_val(a, "--engine", ".work/q4x-35b-dflash")
    var passes = Int(arg_val(a, "--passes", "5"))
    var n_tok = Int(arg_val(a, "--n", "384"))

    if prompt_file == String(""):
        print("usage: qwen_plan_loop.mojo --prompt-file FILE [--out-dir DIR] [--passes N] [--n TOKENS] [--model GGUF] [--engine BIN]")
        return

    var base = read_text(prompt_file)
    _ = run("mkdir -p " + out_dir)
    var tok = Tokenizer(model)
    var ok_all = True

    var i = 1
    while i <= passes:
        var out_path = out_dir + "/pass_" + String(i) + ".txt"
        var log_path = out_dir + "/pass_" + String(i) + ".log"
        var prompt = base + "\nPass " + String(i) + "/" + String(passes) + "."
        var ctx_path = getenv("QWEN_CONTEXT_FILE", ".work/qwen-context.txt")
        var ctx_prefix = String("")
        try:
            ctx_prefix = read_text(ctx_path)
        except:
            raise Error("FAIL: missing required context file: " + ctx_path)
        if ctx_prefix.byte_length() == 0:
            raise Error("FAIL: empty context file: " + ctx_path)
        print("context_file=" + ctx_path + " bytes=" + String(ctx_prefix.byte_length()))
        var full = "<|im_start|>system\n" + ctx_prefix + "\nNo MCP tools available. Do not emit tool calls. Answer directly.<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\nSTEP: "
        var ids = tok.encode(full)
        var cmd = "env Q4X_LOOP_MIX=0 Q4X_LOOP_DIR= " + engine + " " + model + " " + String(n_tok) + " " + join_ids(ids)
        var attempt = 0
        var txt = String("")
        var bad = True
        var fmt = False
        while attempt < 2:
            var raw = run(cmd)
            var logp = log_path
            if attempt > 0:
                logp = out_dir + "/pass_" + String(i) + ".retry" + String(attempt) + ".log"
            write_text(logp, raw)
            var out_ids = parse_ids_line(raw)
            var decoded = tok.decode(out_ids, False, True)
            txt = trim_schema(String(String("STEP: " + String(decoded)).strip()))
            bad = is_degenerate(txt)
            fmt = has_format(txt)
            if (not bad) and fmt:
                break
            attempt += 1
        write_text(out_path, txt)
        var ok = (not bad) and fmt
        if not ok:
            ok_all = False
        print("done " + String(i) + " bytes " + String(txt.byte_length()) + " degenerate " + String(bad) + " format " + String(fmt) + " attempt " + String(attempt + 1))
        i += 1
    print("ALL_OK " + String(ok_all))
