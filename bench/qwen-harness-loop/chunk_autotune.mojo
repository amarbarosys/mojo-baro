from std.collections import List
from std.sys.arg import argv


def has_flag(args: List[String], flag: String) -> Bool:
    for a in args:
        if a == flag:
            return True
    return False


def build_probe_plan() -> List[String]:
    var chunks = List[Int]()
    chunks.append(4096)
    chunks.append(8192)
    chunks.append(16384)
    var sizes = List[Int]()
    sizes.append(1)
    sizes.append(4)
    sizes.append(16)

    var plan = List[String]()
    for i in range(len(chunks)):
        for j in range(len(sizes)):
            var c = String(chunks[i])
            var k = String(sizes[j])
            var gpu_cmd = "QWEN_MODE=longctx Q4X_TMAX=262144 Q4X_PREFILL=1 Q4X_SPEC=0 Q4X_CHUNK=" + c + " bench/qwen-harness-loop/serve_champion.sh"
            plan.append(c + "," + k + ",0.000,0.0,0.0,GPU_STEP: " + gpu_cmd)
    return plan^


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)


def self_test() raises:
    var plan = build_probe_plan()
    expect(len(plan) == 9, "3 chunks x 3 prompt sizes = 9")
    expect("4096," in plan[0], "4096 first")
    expect("8192," in plan[3], "8192 second")
    expect("16384," in plan[6], "16384 third")
    print("PASS chunk_autotune self_test")


def main() raises:
    var args = List[String]()
    for i in range(len(argv())):
        args.append(String(argv()[i]))
    if has_flag(args, "--help"):
        print("usage: chunk-autotune [--csv] [--self-test]")
        return
    if has_flag(args, "--self-test"):
        self_test()
        return

    var plan = build_probe_plan()
    print("chunk,prompt_k,dt_s,prefill_tok_s,gen_tok_s,gpu_cmd")
    for i in range(len(plan)):
        print(plan[i])
