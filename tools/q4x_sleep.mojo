"""Native Mojo sleep consolidation, -> arrow debloating, synaptic pruning, and rollback."""

from std.collections import List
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
    print("usage: q4x-sleep --self-test | --prune NEURON.md LESSON [MAX_LESSONS]")
