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


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)


def verify_candidate_changed(base_bytes: Int, cand_bytes: Int, diff_count: Int) -> Bool:
    # Reject unchanged BF16 probes (zero diff) or empty/corrupt candidate
    if cand_bytes <= 0 or base_bytes <= 0:
        return False
    if diff_count <= 0:
        return False
    return True


def has_signal(score_plus: Float64, score_minus: Float64, min_delta: Float64 = 1e-6) -> Bool:
    var d = score_plus - score_minus
    if d < 0.0:
        d = -d
    return d >= min_delta


def build_score_cmd(engine: String, pack: String, adapter_dir: String, prompt_ids: String, force_ids: String) -> String:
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
        + prompt_ids
    )


def self_test() raises:
    expect(not verify_candidate_changed(1024, 1024, 0), "reject unchanged bf16 probe")
    expect(verify_candidate_changed(1024, 1024, 12), "accept changed probe")
    expect(not has_signal(-2.5, -2.5), "reject no-signal")
    expect(has_signal(-2.4, -2.5), "accept real signal")
    var cmd = build_score_cmd(".work/q4x-dev-logp", "pack.gguf", ".work/cand_plus", "11751", "13,561")
    expect("Q4X_LOOP_MIX=1" in cmd and "Q4X_LOOP_DEPTH=3" in cmd and "Q4X_DEVARG=0" in cmd and "Q4X_SPEC=0" in cmd, "loop+full-logits env")
    expect("Q4X_FORCE_LOGP=1" in cmd and "Q4X_LOOP_DIR=.work/cand_plus" in cmd, "score cmd")
    print("PASS loop_adapter_train self_test")


def main() raises:
    var args = List[String]()
    for i in range(len(argv())):
        args.append(String(argv()[i]))
    if has_flag(args, "--help"):
        print("usage: loop-adapter-train [--seed 42] [--eps 0.01] [--steps 10] [--train PATH] [--holdout PATH] [--adapter-dir DIR] [--out-dir DIR] [--dry-run] [--self-test]")
        return
    if has_flag(args, "--self-test"):
        self_test()
        return

    var seed = Int(atol(arg_val(args, "--seed", "42")))
    var eps = arg_val(args, "--eps", "0.01")
    var steps = Int(atol(arg_val(args, "--steps", "10")))
    var train_path = arg_val(args, "--train", "bench/qwen-harness-loop/sft_train.jsonl")
    var holdout_path = arg_val(args, "--holdout", "bench/qwen-harness-loop/sft_holdout.jsonl")
    var adapter_dir = arg_val(args, "--adapter-dir", "/home/mario/Models/Qwen4-35B-A3B-BARO/loop-adapter")
    var out_dir = arg_val(args, "--out-dir", ".work/loop-spsa")

    expect(train_path != holdout_path, "train and holdout must be separated")
    print(
        "loop_adapter_train: seed="
        + String(seed)
        + " eps="
        + eps
        + " steps="
        + String(steps)
        + " train="
        + train_path
        + " holdout="
        + holdout_path
        + " adapter="
        + adapter_dir
        + " out="
        + out_dir
    )
