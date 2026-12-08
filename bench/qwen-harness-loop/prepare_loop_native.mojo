from std.python import Python, PythonObject


def to_qwen_chat(sys_c: String, usr_c: String, ast_c: String) -> String:
    return (
        "<|im_start|>system\n" + sys_c + "<|im_end|>\n"
        + "<|im_start|>user\n" + usr_c + "<|im_end|>\n"
        + "<|im_start|>assistant\n" + ast_c + "<|im_end|>\n"
    )


def convert(src: String, dst: String) raises -> Int:
    var py = Python.import_module("builtins")
    var json = Python.import_module("json")
    var fin = py.open(src, "r")
    var fout = py.open(dst, "w")
    var count = 0
    for line in fin:
        var s = String(py=line.strip())
        if s.byte_length() == 0:
            continue
        var rec = json.loads(line)
        var msgs = rec["messages"]
        var sys_c = String(py=msgs[0]["content"])
        var usr_c = String(py=msgs[1]["content"])
        var ast_c = String(py=msgs[2]["content"])
        var out = Python.dict()
        out["id"] = rec["id"]
        out["source"] = rec.get("source", "claude")
        out["prompt"] = "<|im_start|>system\n" + sys_c + "<|im_end|>\n<|im_start|>user\n" + usr_c + "<|im_end|>\n<|im_start|>assistant\n"
        out["completion"] = ast_c + "<|im_end|>"
        out["text"] = to_qwen_chat(sys_c, usr_c, ast_c)
        _ = fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        count += 1
    _ = fin.close()
    _ = fout.close()
    return count


def main() raises:
    var base = "bench/qwen-harness-loop/mined"
    var n_tr = convert(base + "/sft_train.jsonl", base + "/loop_train.jsonl")
    var n_ho = convert(base + "/sft_holdout.jsonl", base + "/loop_holdout.jsonl")
    print("LOOP_NATIVE_DONE loop_train=" + String(n_tr) + " loop_holdout=" + String(n_ho))
