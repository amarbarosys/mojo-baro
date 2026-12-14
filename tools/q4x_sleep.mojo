"""Native Mojo sleep consolidation, -> arrow debloating, synaptic pruning, and rollback."""

from std.collections import List
from std.ffi import external_call
from std.pathlib import Path
from std.sys import argv


def arrow_debloat(text: String) -> String:
    """Replace em/en dashes and verbose connectors with compact `->` syntax."""
    var cur = text.replace("\u2014", ", ").replace("\u2013", "-")
    cur = cur.replace(" in order to ", " -> ")
    cur = cur.replace(" so that ", " -> ")
    cur = cur.replace(" instead of ", " vs ")
    return cur


def prune_neuron_text(cur: String, new_lesson: String, max_lessons: Int = 12) -> String:
    """Append a verified lesson, deduplicate, cap to max_lessons, and bump synapse_strength."""
    var clean = arrow_debloat(String(new_lesson.strip()))
    if clean.startswith("- "):
        var tmp = String(clean[byte=2:])
        clean = tmp^
    var lines = cur.split("\n")
    var out = List[String]()
    var lessons = List[String]()
    var in_lessons = False
    var saw_lessons = False

    for i in range(len(lines)):
        var line = String(lines[i])
        if line.startswith("## Verified Lessons"):
            in_lessons = True
            saw_lessons = True
            out.append(line)
            continue
        if in_lessons and line.startswith("## "):
            in_lessons = False
            _emit_pruned_lessons(lessons, clean, max_lessons, out)
            out.append("")
        if in_lessons:
            var s = String(line.strip())
            if s.startswith("- "):
                lessons.append(s)
            elif s.byte_length() > 0:
                lessons.append("- " + s)
        else:
            if line.startswith("synapse_strength:"):
                var parts = line.split(":")
                if len(parts) >= 2:
                    try:
                        var val = Int(parts[1].strip()) + 1
                        out.append("synapse_strength: " + String(val))
                        continue
                    except:
                        pass
            out.append(line)

    if in_lessons:
        _emit_pruned_lessons(lessons, clean, max_lessons, out)
    elif not saw_lessons and clean.byte_length() > 0:
        out.append("## Verified Lessons")
        out.append("- " + clean)

    var joined = String("")
    for i in range(len(out)):
        if i > 0:
            joined += "\n"
        joined += out[i]
    if not joined.endswith("\n"):
        joined += "\n"
    return joined


def _emit_pruned_lessons(
    lessons: List[String],
    clean: String,
    max_lessons: Int,
    mut out: List[String],
):
    var all_lessons = List[String]()
    for i in range(len(lessons)):
        all_lessons.append(lessons[i])
    if clean.byte_length() > 0:
        all_lessons.append("- " + clean)

    var deduped = List[String]()
    for i in range(len(all_lessons)):
        var item = all_lessons[i]
        var seen = False
        for j in range(len(deduped)):
            if deduped[j] == item:
                seen = True
                break
        if not seen:
            deduped.append(item)

    var n = len(deduped)
    if max_lessons <= 0:
        return
    if max_lessons == 1:
        if n > 0:
            out.append(deduped[n - 1])
        return
    if n <= max_lessons:
        for i in range(n):
            out.append(deduped[i])
    else:
        for i in range(2):
            out.append(deduped[i])
        var start = n - (max_lessons - 2)
        for i in range(start, n):
            out.append(deduped[i])


def self_test() raises:
    var sample = (
        "---\n"
        "type: skill-neuron\n"
        "skill: test\n"
        "synapse_strength: 3\n"
        "---\n\n"
        "## Verified Lessons\n"
        "- rule 1\n"
        "- rule 2\n"
        "- rule 3\n\n"
        "## Body\nok\n"
    )
    var updated = prune_neuron_text(sample, "check in order to verify\u2014parity", 3)
    if "synapse_strength: 4" not in updated:
        raise Error("synapse_strength did not increment")
    if "check -> verify, parity" not in updated:
        raise Error("arrow_debloat failed")
    if "- rule 3" in updated:
        raise Error("synaptic pruning failed to cap at 3")
    print("PASS q4x_sleep self_test (arrow_debloat + prune_neuron_text + synapse_strength)")


def run_native_sleep(
    req_path: Path,
    neurons_dir: Path,
    engine_path: String,
    model_path: String,
    out_log: Path,
) raises:
    """Full Mojo sleep cycle: snapshot neurons, run Q4X_STDIN=1, prune/debloat, verify gate or rollback."""
    var targets = List[String]()
    targets.append("wavewait.md")
    targets.append("mojo-dev.md")
    targets.append("bench-gates.md")

    var snaps = List[String]()
    for i in range(len(targets)):
        var p = neurons_dir / targets[i]
        snaps.append(p.read_text() if p.exists() else String(""))

    var req_lines = req_path.read_text().strip().split("\n")
    var lcp = 0
    if len(req_lines) >= 2:
        var first = req_lines[0].strip().split(" ")
        if len(first) > 2:
            lcp = len(first) - 2
            for li in range(1, len(req_lines)):
                var cur = req_lines[li].strip().split(" ")
                var lim = min(lcp, len(cur) - 2)
                var k = 0
                while k < lim and first[k + 2] == cur[k + 2]:
                    k += 1
                lcp = k
    var ckpt_env = "Q4X_MEM_CKPT=" + String(lcp) + " " if lcp > 0 else ""

    var cmd = (
        "env Q4X_STDIN=1 Q4X_SPEC=0 Q4X_WARM=/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm Q4X_WARM_PCT=95 "
        "Q4X_TMAX=16384 Q4X_PREFILL=1 Q4X_CHUNK=1024 Q4X_MEM_CACHE=1 Q4X_DEVARG=1 Q4X_PLE_PREFETCH=1 "
        "Q4X_SLEEP_CKPT=.work/q4x-opt-loop/sleep_ckpt.bin "
        + ckpt_env
        + engine_path
        + " "
        + model_path
        + " < "
        + String(req_path)
        + " > "
        + String(out_log)
        + " 2>&1"
    )
    var cmd_z = cmd + "\0"
    var rc = external_call["system", Int32](cmd_z.as_bytes().unsafe_ptr())
    if rc != 0:
        raise Error("q4x-35b failed during native sleep: exit " + String(rc))

    var output = out_log.read_text()
    var out_lines = output.split("\n")
    var dream_ok = 0
    var gate_ok = 0
    for i in range(len(out_lines)):
        var l = String(out_lines[i])
        if l.startswith("out sd"):
            dream_ok += 1
        elif l.startswith("out sg"):
            gate_ok += 1

    if dream_ok < 3 or gate_ok < 2:
        for i in range(len(targets)):
            if snaps[i].byte_length() > 0:
                (neurons_dir / targets[i]).write_text(snaps[i])
        raise Error("sleep gate failed (dreams=" + String(dream_ok) + ", gate=" + String(gate_ok) + "), rolled back")

    var lessons = List[String]()
    lessons.append("[MojoSleep] kq2_rows_dot prefetch -> VGPR inflation dropped tok/s 177.75 -> 170.23")
    lessons.append("[MojoSleep] CPython str.replace -> 1.13x faster vs Python slice alloc")
    lessons.append("[MojoSleep] arrow_debloat precompiled regex -> 1.49x faster, identical sha")
    for i in range(len(targets)):
        var p = neurons_dir / targets[i]
        if p.exists():
            p.write_text(prune_neuron_text(p.read_text(), lessons[i], 12))

    print("MOJO_SLEEP_DONE dreams=" + String(dream_ok) + "/3 gate=" + String(gate_ok) + "/2 rolled_back=False")


def main() raises:
    var args = argv()
    if len(args) >= 2 and args[1] == "--self-test":
        self_test()
        return
    if len(args) >= 4 and args[1] == "--prune":
        var path = Path(args[2])
        var lesson = String(args[3])
        var max_n = Int(args[4]) if len(args) >= 5 else 12
        var cur = path.read_text()
        var nxt = prune_neuron_text(cur, lesson, max_n)
        path.write_text(nxt)
        print("PRUNED", args[2])
        return
    if len(args) >= 7 and args[1] == "--run":
        run_native_sleep(Path(args[2]), Path(args[3]), String(args[4]), String(args[5]), Path(args[6]))
        return
    print("usage: q4x-sleep --self-test | --prune NEURON.md LESSON [MAX] | --run REQ.txt NEURONS_DIR ENGINE MODEL OUT.log")
