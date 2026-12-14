from std.memory import ArcPointer
from std.testing import assert_true, assert_equal
import std.random as random
from grammar.automaton import Automaton, Bitset
from grammar.json_value import parse_json_file
from grammar.json_schema import compile_root_schema
from grammar.vocab import Vocab, load_vocab
from grammar.trie import TokenTrie, build_trie
from grammar.matcher import Matcher

comptime PACK_DIR = ".work/engine-pack-q4"
comptime CAP = 7
comptime WALKS = 5
comptime STEPS = 160


def paths() -> List[String]:
    var o = List[String]()
    o.append("grammar/corpus/01_simple_required.json")
    o.append("grammar/corpus/02_optional_params.json")
    o.append("grammar/corpus/03_nested_object.json")
    o.append("grammar/corpus/04_array_of_objects.json")
    o.append("grammar/corpus/05_enum_strings.json")
    o.append("grammar/corpus/06_enum_numbers.json")
    o.append("grammar/corpus/07_plain_string.json")
    o.append("grammar/corpus/08_number_exponent.json")
    o.append("grammar/corpus/09_parallel_tool_calls.json")
    o.append("grammar/corpus/10_bool_field.json")
    o.append("grammar/corpus/11_null_field.json")
    o.append("grammar/corpus/12_const_field.json")
    o.append("grammar/corpus/13_pattern_identifier.json")
    o.append("grammar/corpus/14_min_max_items_array.json")
    o.append("grammar/corpus/15_min_max_length_string.json")
    o.append("grammar/corpus/16_deep_nesting.json")
    o.append("grammar/corpus/17_array_of_enums.json")
    o.append("grammar/corpus/18_array_of_strings_pattern.json")
    o.append("grammar/corpus/19_all_types_object.json")
    o.append("grammar/corpus/20_multi_optional.json")
    o.append("grammar/corpus/21_weather_tool_call.json")
    o.append("grammar/corpus/22_search_tool_call.json")
    o.append("grammar/corpus/23_coordinates_array.json")
    o.append("grammar/corpus/24_negative_number_field.json")
    o.append("grammar/corpus/25_const_and_enum_mixed.json")
    o.append("grammar/corpus/26_string_no_bounds.json")
    o.append("grammar/corpus/27_nested_array_of_objects_optional.json")
    o.append("grammar/corpus/28_boolean_enum_like.json")
    o.append("grammar/corpus/29_email_pattern.json")
    o.append("grammar/corpus/30_percentage_number.json")
    o.append("grammar/corpus/31_empty_object_allowed.json")
    o.append("grammar/corpus/32_tool_call_full.json")
    return o^


def legal(mut m: Matcher, mut mask: Bitset) -> List[Int]:
    m.fill_mask(mask)
    var out: List[Int] = []
    for i in range(mask.n):
        if mask.get_bit(i):
            out.append(i)
    return out^


def oracle(mut m: Matcher, mut mask: Bitset, cap: Int) -> List[Int]:
    var snap = m.snapshot()
    var out: List[Int] = []
    while len(out) < cap and not m.is_terminated():
        var l = legal(m, mask)
        if len(l) != 1:
            break
        _ = m.accept(l[0])
        out.append(l[0])
    m.rollback(snap)
    return out^


def main() raises:
    random.seed(77)
    var vocab = load_vocab(PACK_DIR)
    var vp = ArcPointer(vocab^)
    var trie = build_trie(vp[])
    var tp = ArcPointer(trie^)
    var mask = Bitset(vp[].vocab_size)
    var positions = 0
    var fired = 0
    var forced_total = 0
    var longest = 0
    var schemas = 0
    var missed = 0
    var ps = paths()
    for pi in range(len(ps)):
        var path = ps[pi]
        schemas += 1
        for w in range(WALKS):
            var doc = parse_json_file(path)
            var a = Automaton()
            _ = compile_root_schema(a, doc)
            var m = Matcher(a^, tp, vp)
            for _ in range(STEPS):
                positions += 1
                var o = oracle(m, mask, CAP)
                var snap = m.snapshot()
                var got: List[Int] = []
                var n = m.forced(got, CAP)
                assert_equal(n, len(got), "forced return equals appended count in " + path)
                assert_true(len(got) <= len(o), "forced run longer than the one-legal-token oracle in " + path)
                for k in range(len(got)):
                    assert_equal(got[k], o[k], "forced token differs from the oracle in " + path)
                missed += len(o) - len(got)
                if n > 0:
                    fired += 1
                    forced_total += n
                    if n > longest:
                        longest = n
                m.rollback(snap)
                assert_equal(m.forced(got, 0), 0, "cap 0 appends nothing")
                var l = legal(m, mask)
                if len(l) == 0 or m.is_terminated():
                    break
                _ = m.accept(l[Int(random.random_ui64(0, UInt64(len(l) - 1)))])
    assert_true(schemas >= 30, "schema corpus found")
    assert_equal(missed, 0, "the first-byte precheck lost a forced token")
    print("forced: schemas", schemas, " positions", positions, " positions with forced > 0:", fired, " forced tokens", forced_total, " longest run", longest, " oracle tokens missed by the first-byte precheck:", missed)
    print("PASS forced == one-legal-token oracle on every position of the random walks")
