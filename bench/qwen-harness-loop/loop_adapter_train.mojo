from std.collections import List
from std.math import isinf, isnan
from std.pathlib import Path
from std.subprocess import run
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


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)


def is_safe_id_csv(s: String) -> Bool:
    if s.byte_length() == 0:
        return False
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if not ((c >= UInt8(48) and c <= UInt8(57)) or c == UInt8(44)):
            return False
    return True


def is_safe_path(s: String) -> Bool:
    if s.byte_length() == 0:
        return False
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(59) or c == UInt8(38) or c == UInt8(124) or c == UInt8(96) or c == UInt8(36) or c == UInt8(39) or c == UInt8(34):
            return False
    return True


def extract_json_int_array(line: String, key: String) raises -> String:
    var k = "\"" + key + "\""
    var pos = line.find(k)
    if pos == -1:
        raise Error("FAIL: missing key " + key)
    var lb = line.find("[", pos + k.byte_length())
    var rb = line.find("]", lb + 1)
    if lb == -1 or rb == -1 or rb <= lb + 1:
        raise Error("FAIL: invalid array for " + key)
    var inner = String(line[byte=lb + 1:rb]).replace(" ", "")
    if not is_safe_id_csv(inner):
        raise Error("FAIL: non-int array for " + key)
    return inner


struct TracePair(Movable, Copyable):
    var prompt_ids: String
    var target_ids: String

    def __init__(out self, prompt_ids: String, target_ids: String):
        self.prompt_ids = prompt_ids
        self.target_ids = target_ids


def load_pretokenized_jsonl(path: String) raises -> List[TracePair]:
    var txt = Path(path).read_text()
    var lines = txt.split("\n")
    var out = List[TracePair]()
    for i in range(len(lines)):
        var ln = String(lines[i]).strip()
        if ln == "":
            continue
        var pids = extract_json_int_array(String(ln), "prompt_ids")
        var tids = extract_json_int_array(String(ln), "target_ids")
        out.append(TracePair(pids, tids))
    if len(out) == 0:
        raise Error("FAIL: empty pretokenized jsonl: " + path)
    return out^


def check_disjoint(train: List[TracePair], holdout: List[TracePair]) raises:
    for i in range(len(train)):
        for j in range(len(holdout)):
            if train[i].prompt_ids == holdout[j].prompt_ids and train[i].target_ids == holdout[j].target_ids:
                raise Error("FAIL: train/holdout exact-pair overlap")


def verify_candidate_shas(base_sha: String, plus_sha: String, minus_sha: String) -> Bool:
    if base_sha == "" or plus_sha == "" or minus_sha == "":
        return False
    if plus_sha == base_sha or minus_sha == base_sha or plus_sha == minus_sha:
        return False
    return True


def has_signal(score_plus: Float64, score_minus: Float64, min_delta: Float64 = 1e-6) -> Bool:
    var d = score_plus - score_minus
    if d < 0.0:
        d = -d
    return d >= min_delta


def parse_finite_float(s: String) raises -> Float64:
    var t = String(s.strip())
    if t.byte_length() == 0:
        raise Error("FAIL: empty float")
    var has_digit = False
    var b = t.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c >= UInt8(48) and c <= UInt8(57):
            has_digit = True
        elif c == UInt8(45) or c == UInt8(43) or c == UInt8(46) or c == UInt8(101) or c == UInt8(69):
            pass
        else:
            raise Error("FAIL: non-numeric float: " + t)
    if not has_digit:
        raise Error("FAIL: no digits in float: " + t)
    var v = atof(t)
    if isnan(v) or isinf(v):
        raise Error("FAIL: non-finite float: " + t)
    return v


def parse_force_logp_mean(output: String, expected_dir: String = "", require_adapter: Bool = True) raises -> Float64:
    if require_adapter:
        if expected_dir != "":
            var want = "q4x: loop adapter loaded " + expected_dir + "/loop_adapter_mlx.safetensors depth 3"
            if want not in output:
                raise Error("FAIL: missing exact adapter attestation: " + want)
        else:
            if "q4x: loop adapter loaded" not in output or "depth 3" not in output:
                raise Error("FAIL: missing adapter/depth 3 attestation")
    var key = "FORCE_LOGP_SUM "
    var idx = output.find(key)
    if idx == -1:
        raise Error("FAIL: missing FORCE_LOGP_SUM in engine output")
    var midx = output.find("mean=", idx)
    if midx == -1:
        raise Error("FAIL: missing mean= in FORCE_LOGP_SUM")
    var start = midx + 5
    var end = output.find(" ", start)
    if end == -1:
        end = output.find("\n", start)
    if end == -1:
        end = output.byte_length()
    return parse_finite_float(String(output[byte=start:end]))


def build_score_cmd(engine: String, pack: String, adapter_dir: String, prompt_ids: String, force_ids: String) raises -> String:
    expect(is_safe_path(engine) and is_safe_path(pack) and is_safe_path(adapter_dir), "unsafe path")
    expect(is_safe_id_csv(prompt_ids) and is_safe_id_csv(force_ids), "unsafe id csv")
    return (
        "Q4X_LOOP_MIX=1 Q4X_LOOP_DEPTH=3 Q4X_DEVARG=0 Q4X_SPEC=0 Q4X_FORCE_LOGP=1 Q4X_FORCE="
        + force_ids
        + " Q4X_LOOP_DIR="
        + adapter_dir
        + " "
        + engine
        + " "
        + pack
        + " 1 "
        + prompt_ids.replace(",", " ")
    )


def effective_payload_sha(safetensors_path: String) raises -> String:
    expect(is_safe_path(safetensors_path), "unsafe safetensors path")
    var cmd = (
        "python3 -c 'import hashlib, struct\n"
        + "b=open(\"" + safetensors_path + "\",\"rb\").read()\n"
        + "h=struct.unpack(\"<Q\",b[:8])[0]\n"
        + "off=8+h\n"
        + "p=b[off:off+819200]\n"
        + "assert len(p)==819200, len(p)\n"
        + "slots=[10,11,12,13,14,20,21,22,23,24]\n"
        + "hasher=hashlib.sha256()\n"
        + "for s in slots:\n"
        + "  hasher.update(p[s*32768:(s+1)*32768])\n"
        + "print(hasher.hexdigest())'"
    )
    return String(String(run(cmd)).strip())


def count_csv(s: String) -> Int:
    if s == "":
        return 0
    return len(s.split(","))


def parse_tagged_force_logp(output: String, tag: String, expected_n: Int = 0) raises -> Float64:
    var key = "FORCE_LOGP_TAG tag=" + tag + " "
    var idx = output.find(key)
    if idx == -1:
        raise Error("FAIL: missing FORCE_LOGP_TAG for tag=" + tag)
    if output.find(key, idx + 1) != -1:
        raise Error("FAIL: duplicate FORCE_LOGP_TAG for tag=" + tag)
    if expected_n > 0:
        var nkey = " n=" + String(expected_n)
        var line_end = output.find("\n", idx)
        if line_end == -1:
            line_end = output.byte_length()
        var line = String(output[byte=idx:line_end])
        if nkey not in line:
            raise Error("FAIL: expected" + nkey + " in " + line)
    var midx = output.find("mean=", idx)
    if midx == -1:
        raise Error("FAIL: missing mean= in FORCE_LOGP_TAG")
    var start = midx + 5
    var end = output.find(" ", start)
    if end == -1:
        end = output.find("\n", start)
    if end == -1:
        end = output.byte_length()
    return parse_finite_float(String(output[byte=start:end]))


def self_test() raises:
    expect(not verify_candidate_shas("a", "a", "b"), "reject plus==base")
    expect(not verify_candidate_shas("a", "b", "b"), "reject plus==minus")
    expect(verify_candidate_shas("a", "b", "c"), "accept distinct shas")
    expect(not has_signal(-2.5, -2.5), "reject no-signal")
    expect(has_signal(-2.4, -2.5), "accept real signal")
    var parsed = parse_force_logp_mean("q4x: loop adapter loaded /tmp/a/loop_adapter_mlx.safetensors depth 3\nFORCE_LOGP_SUM sum=-4.5 mean=-2.25 n=2\n", "/tmp/a", True)
    expect(parsed < -2.2 and parsed > -2.3, "parse mean=-2.25")
    var tparsed = parse_tagged_force_logp("FORCE_LOGP_TAG tag=row0 sum=-4.5 mean=-2.25 n=2\n", "row0", 2)
    expect(tparsed < -2.2 and tparsed > -2.3, "parse tagged mean=-2.25")
    var tr = List[TracePair]()
    tr.append(TracePair("1,2", "3,4"))
    var ho = List[TracePair]()
    ho.append(TracePair("5,6", "7,8"))
    check_disjoint(tr, ho)
    var cmd = build_score_cmd(".work/q4x-dev-logp", "pack.gguf", ".work/cand_plus", "11751,13", "13,561")
    expect("Q4X_LOOP_MIX=1" in cmd and "Q4X_LOOP_DEPTH=3" in cmd and "Q4X_DEVARG=0" in cmd and "Q4X_SPEC=0" in cmd, "loop+full-logits env")
    expect(" 1 11751 13" in cmd and "Q4X_FORCE=13,561" in cmd, "space-separated prompt_ids and csv Q4X_FORCE")
    print("PASS loop_adapter_train self_test")


def score_corpus_resident(engine: String, pack: String, adapter_dir: String, corpus: List[TracePair], stdin_file: String) raises -> Float64:
    expect(is_safe_path(engine) and is_safe_path(pack) and is_safe_path(adapter_dir) and is_safe_path(stdin_file), "unsafe path")
    var lines = String("")
    for i in range(len(corpus)):
        expect(is_safe_id_csv(corpus[i].prompt_ids) and is_safe_id_csv(corpus[i].target_ids), "unsafe id csv")
        lines += "r" + String(i) + " 1 @FORCE=" + corpus[i].target_ids + " " + corpus[i].prompt_ids.replace(",", " ") + "\n"
    Path(stdin_file).write_text(lines)
    var cmd = (
        "Q4X_STDIN=1 Q4X_LOOP_MIX=1 Q4X_LOOP_DEPTH=3 Q4X_DEVARG=0 Q4X_SPEC=0 Q4X_FORCE_LOGP=1 Q4X_LOOP_DIR="
        + adapter_dir
        + " "
        + engine
        + " "
        + pack
        + " < "
        + stdin_file
    )
    var out = String(run(cmd))
    var want = "q4x: loop adapter loaded " + adapter_dir + "/loop_adapter_mlx.safetensors depth 3"
    if want not in out:
        raise Error("FAIL: missing exact adapter attestation in resident mode: " + want)
    var total: Float64 = 0.0
    for i in range(len(corpus)):
        total += parse_tagged_force_logp(out, "r" + String(i), count_csv(corpus[i].target_ids))
    return total / Float64(len(corpus))


def score_corpus(engine: String, pack: String, adapter_dir: String, corpus: List[TracePair]) raises -> Float64:
    var total: Float64 = 0.0
    for i in range(len(corpus)):
        var cmd = build_score_cmd(engine, pack, adapter_dir, corpus[i].prompt_ids, corpus[i].target_ids)
        total += parse_force_logp_mean(String(run(cmd)), adapter_dir, True)
    return total / Float64(len(corpus))


def main() raises:
    var args = List[String]()
    for i in range(len(argv())):
        args.append(String(argv()[i]))
    if has_flag(args, "--help"):
        print("usage: loop-adapter-train --seed N --train PATH --holdout PATH [--eps 0.01] [--resident] [--adapter-dir DIR] [--out-dir DIR] [--engine BIN] [--pack GGUF] [--self-test]")
        return
    if has_flag(args, "--self-test"):
        self_test()
        return

    var seed_str = arg_val(args, "--seed", "")
    if seed_str == "":
        raise Error("FAIL: --seed is required")
    var seed = Int(atol(seed_str))
    var eps_str = arg_val(args, "--eps", "0.01")
    var eps_val = parse_finite_float(eps_str)
    expect(eps_val > 0.0, "--eps must be > 0")
    var eps = String(eps_val)
    var train_path = arg_val(args, "--train", "")
    var holdout_path = arg_val(args, "--holdout", "")
    expect(train_path != "" and holdout_path != "" and train_path != holdout_path, "separated --train and --holdout required")
    var adapter_dir = arg_val(args, "--adapter-dir", "/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter")
    var out_dir = arg_val(args, "--out-dir", ".work/loop-spsa")
    var engine = arg_val(args, "--engine", ".work/q4x-dev-logp")
    var pack = arg_val(args, "--pack", "/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf")
    expect(is_safe_path(out_dir) and is_safe_path(adapter_dir), "unsafe dir")

    var train_corpus = load_pretokenized_jsonl(train_path)
    var holdout_corpus = load_pretokenized_jsonl(holdout_path)
    check_disjoint(train_corpus, holdout_corpus)

    expect(not Path(out_dir + "/cand_plus").exists(), "out_dir/cand_plus already exists (require fresh out_dir)")
    expect(not Path(out_dir + "/cand_minus").exists(), "out_dir/cand_minus already exists (require fresh out_dir)")
    expect(not Path(out_dir + "/best").exists(), "out_dir/best already exists (require fresh out_dir)")
    var gen_cmd = (
        "python3 -c 'import os, random, struct\n"
        + "b=bytearray(open(\"" + adapter_dir + "/loop_adapter_mlx.safetensors\",\"rb\").read())\n"
        + "h=struct.unpack(\"<Q\",b[:8])[0]\n"
        + "off=8+h\n"
        + "assert len(b)>=off+819200, len(b)\n"
        + "rng=random.Random(" + String(seed) + ")\n"
        + "bp=bytearray(b)\n"
        + "bm=bytearray(b)\n"
        + "e=float(" + eps + ")\n"
        + "for s in [10,11,12,13,14,20,21,22,23,24]:\n"
        + "  for idx in range(s*32768, (s+1)*32768, 4):\n"
        + "    v=struct.unpack_from(\"<f\", b, off+idx)[0]\n"
        + "    d=e if rng.random()<0.5 else -e\n"
        + "    struct.pack_into(\"<f\", bp, off+idx, v+d)\n"
        + "    struct.pack_into(\"<f\", bm, off+idx, v-d)\n"
        + "os.makedirs(\"" + out_dir + "/cand_plus\", exist_ok=True)\n"
        + "os.makedirs(\"" + out_dir + "/cand_minus\", exist_ok=True)\n"
        + "open(\"" + out_dir + "/cand_plus/loop_adapter_mlx.safetensors\",\"wb\").write(bp)\n"
        + "open(\"" + out_dir + "/cand_minus/loop_adapter_mlx.safetensors\",\"wb\").write(bm)'"
    )
    _ = run(gen_cmd)

    var base_sha = effective_payload_sha(adapter_dir + "/loop_adapter_mlx.safetensors")
    var plus_sha = effective_payload_sha(out_dir + "/cand_plus/loop_adapter_mlx.safetensors")
    var minus_sha = effective_payload_sha(out_dir + "/cand_minus/loop_adapter_mlx.safetensors")
    expect(verify_candidate_shas(base_sha, plus_sha, minus_sha), "effective 819200B payload sha256 check failed")

    var resident = has_flag(args, "--resident")
    var s_base: Float64 = 0.0
    var s_plus: Float64 = 0.0
    var s_minus: Float64 = 0.0
    if resident:
        s_base = score_corpus_resident(engine, pack, adapter_dir, train_corpus, out_dir + "/train_base.stdin")
        s_plus = score_corpus_resident(engine, pack, out_dir + "/cand_plus", train_corpus, out_dir + "/train_plus.stdin")
        s_minus = score_corpus_resident(engine, pack, out_dir + "/cand_minus", train_corpus, out_dir + "/train_minus.stdin")
    else:
        s_base = score_corpus(engine, pack, adapter_dir, train_corpus)
        s_plus = score_corpus(engine, pack, out_dir + "/cand_plus", train_corpus)
        s_minus = score_corpus(engine, pack, out_dir + "/cand_minus", train_corpus)
    expect(has_signal(s_plus, s_minus), "no-signal between +eps and -eps")

    var best_dir = adapter_dir
    var best_score = s_base
    if s_plus > best_score:
        best_score = s_plus
        best_dir = out_dir + "/cand_plus"
    if s_minus > best_score:
        best_score = s_minus
        best_dir = out_dir + "/cand_minus"

    var promoted = best_dir != adapter_dir
    var holdout_base: Float64 = 0.0
    if resident:
        holdout_base = score_corpus_resident(engine, pack, adapter_dir, holdout_corpus, out_dir + "/holdout_base.stdin")
    else:
        holdout_base = score_corpus(engine, pack, adapter_dir, holdout_corpus)
    var holdout_best = holdout_base
    if promoted:
        if resident:
            holdout_best = score_corpus_resident(engine, pack, best_dir, holdout_corpus, out_dir + "/holdout_best.stdin")
        else:
            holdout_best = score_corpus(engine, pack, best_dir, holdout_corpus)
        _ = run("mkdir -p " + out_dir + "/best && cp -f " + best_dir + "/loop_adapter_mlx.* " + out_dir + "/best/")

    var best_sha = String(base_sha)
    if best_dir == out_dir + "/cand_plus":
        best_sha = String(plus_sha)
    elif best_dir == out_dir + "/cand_minus":
        best_sha = String(minus_sha)

    var heldout_pass = holdout_best >= holdout_base
    var receipt = (
        "{\"seed\":" + String(seed)
        + ",\"train_n\":" + String(len(train_corpus))
        + ",\"holdout_n\":" + String(len(holdout_corpus))
        + ",\"base_score\":" + String(s_base)
        + ",\"plus_score\":" + String(s_plus)
        + ",\"minus_score\":" + String(s_minus)
        + ",\"best_score\":" + String(best_score)
        + ",\"holdout_base_score\":" + String(holdout_base)
        + ",\"holdout_best_score\":" + String(holdout_best)
        + ",\"promoted\":" + ("true" if promoted else "false")
        + ",\"heldout_pass\":" + ("true" if heldout_pass else "false")
        + ",\"base_sha\":\"" + String(base_sha) + "\""
        + ",\"plus_sha\":\"" + String(plus_sha) + "\""
        + ",\"minus_sha\":\"" + String(minus_sha) + "\""
        + ",\"best_sha\":\"" + best_sha + "\"}"
    )
    Path(out_dir + "/receipt.json").write_text(receipt + "\n")
    print(receipt)
