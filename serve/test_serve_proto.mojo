"""`parse_schema_field`: the request-line schema slice used by the
JSON-enforcement lane (briefs/2026-09-16-json-enforcement-lane.md item 1).
Pure string handling, no accelerator, no pack needed.

Build: ./.venv/bin/mojo build serve/test_serve_proto.mojo -I serve -o .work/test_serve_proto
"""
from std.testing import assert_equal
from grammar.json_value import parse_json_bytes
from serve_proto import json_int, parse_schema_field, parse_reasoning_field, parse_request, default_sample_params, SampleParams
from grammar_rt import reasoning_boundary_observe


def main() raises:
    # Absent: the common case, every existing request line before this lane.
    assert_equal(parse_schema_field(String('{"id":1,"prompt":[1,2],"n":8}')), String(""))

    # Present, nested, alongside other fields on both sides.
    var line = String('{"id":1,"prompt":[1,2],"n":8,"schema":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"integer"}}}},"temperature":0.7}')
    var raw = parse_schema_field(line)
    assert_equal(raw, String('{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"integer"}}}}'))
    # And it must actually compile as a schema (json_schema is the consumer).
    var rb = raw.as_bytes()
    var owned = List[UInt8]()
    for i in range(len(rb)):
        owned.append(rb[i])
    var doc = parse_json_bytes(owned^)
    assert_equal(doc.get(doc.root).obj_keys[0], String("type"))

    # A string inside the schema containing an escaped brace/quote must not
    # desync the depth counter.
    var line2 = String('{"id":2,"prompt":[1],"n":1,"schema":{"type":"string","pattern":"\\\\{a\\\\}"},"n2":9}')
    var raw2 = parse_schema_field(line2)
    assert_equal(raw2, String('{"type":"string","pattern":"\\\\{a\\\\}"}'))

    # Malformed (unterminated): returns "", never crashes.
    assert_equal(parse_schema_field(String('{"id":1,"prompt":[1],"n":1,"schema":{"type":"object"')), String(""))

    # parse_request itself is untouched by the new field's presence.
    var id = 0
    var prompt = List[Int]()
    var n = 0
    var spec = False
    var has_spec = False
    var stop = List[List[Int]]()
    var ckpt = List[Int]()
    var sample = default_sample_params()
    var state_save = String("")
    var state_load = String("")
    var state_prefix = False
    var sm_path = String("")
    var sv_path = String("")
    var s_positions = 0
    var s_now_s = Int64(0)
    var err = parse_request(line, id, prompt, n, spec, has_spec, stop, ckpt, sample, state_save, state_load, state_prefix, sm_path, sv_path, s_positions, s_now_s)
    assert_equal(err, String(""))
    assert_equal(id, 1)
    assert_equal(n, 8)

    for bad_int in ["1.5}", "1e3}", "01}", "18446744073709551617}", "-9223372036854775809}"]:
        var pos = 0
        var value = 0
        assert_equal(json_int(String(bad_int), pos, value), False)
    var pos = 0
    var value = 0
    assert_equal(json_int(String("-9223372036854775808]"), pos, value), True)
    assert_equal(value, Int.MIN)
    pos = 0
    assert_equal(json_int(String("9223372036854775807}"), pos, value), True)
    assert_equal(value, Int.MAX)

    for bad_prompt in ["[1 2]", "[,1]", "[1,,2]", "[1,]"]:
        prompt = List[Int]()
        var malformed = String('{"id":2,"n":1,"prompt":') + String(bad_prompt) + "}"
        err = parse_request(malformed, id, prompt, n, spec, has_spec, stop, ckpt, sample, state_save, state_load, state_prefix, sm_path, sv_path, s_positions, s_now_s)
        assert_equal(err != "", True)

    # reasoning field: default true (matches Qwythos's own template default),
    # explicit false, explicit true.
    assert_equal(parse_reasoning_field(String('{"id":1,"prompt":[1],"n":1}')), True)
    assert_equal(parse_reasoning_field(String('{"id":1,"prompt":[1],"n":1,"reasoning":false}')), False)
    assert_equal(parse_reasoning_field(String('{"id":1,"prompt":[1],"n":1,"reasoning":true}')), True)

    # Reasoning-boundary scan: tokens before "</think>" never trip it; the
    # token containing the close does, on the first call after it lands
    # (grammar/test_reasoning_boundary.mojo's own boundary convention).
    var buf = List[UInt8]()
    var b1 = List[UInt8]()
    for c in String("<think>\nreasoning goes here").as_bytes():
        b1.append(c)
    assert_equal(reasoning_boundary_observe(buf, b1), False)
    var b2 = List[UInt8]()
    for c in String("</think>\n").as_bytes():
        b2.append(c)
    assert_equal(reasoning_boundary_observe(buf, b2), True)
    var b3 = List[UInt8]()
    for c in String("{").as_bytes():
        b3.append(c)
    assert_equal(reasoning_boundary_observe(buf, b3), False)

    # A boundary split across two small token appends still fires.
    var buf2 = List[UInt8]()
    var s1 = List[UInt8]()
    for c in String("</thi").as_bytes():
        s1.append(c)
    var s2 = List[UInt8]()
    for c in String("nk>").as_bytes():
        s2.append(c)
    assert_equal(reasoning_boundary_observe(buf2, s1), False)
    assert_equal(reasoning_boundary_observe(buf2, s2), True)

    # Lane features: absent keys leave every shaping default; present keys parse; bad values name the key.
    var base = String('{"id":1,"prompt":[1,2],"n":8')
    var d = default_sample_params()
    var s0 = default_sample_params()
    assert_equal(_parse(base + "}", s0), String(""))
    assert_equal(s0.typical_p, d.typical_p)
    assert_equal(s0.top_n_sigma, Float64(0))
    assert_equal(s0.dry_multiplier, Float64(0))
    assert_equal(s0.dry_allowed_length, 2)
    assert_equal(s0.dry_penalty_last_n, -1)
    assert_equal(len(s0.dry_breakers), 4)
    assert_equal(s0.dry_breakers[0], String("\n"))
    assert_equal(len(s0.logit_bias_ids), 0)
    assert_equal(s0.xtc_probability, Float64(0))
    assert_equal(s0.xtc_threshold, Float64(0.1))
    assert_equal(s0.psv_scale, Float64(0))
    assert_equal(s0.dola_layer, -1)
    assert_equal(s0.dola_beta, Float64(0.1))

    var s1b = default_sample_params()
    var armed = base + ',"logit_bias":[[5,-100],[7, 2.5]],"typical_p":0.9,"top_n_sigma":1.5,"dynatemp_range":0.5,"dynatemp_exponent":2'
    armed += ',"dry_multiplier":0.8,"dry_base":2.0,"dry_allowed_length":3,"dry_penalty_last_n":99999,"dry_sequence_breakers":["\\n","ab","\\u0041"]'
    armed += ',"xtc_probability":0.5,"xtc_threshold":0.2,"psv_scale":1.5,"psv_seed":42,"dola_layer":12,"dola_alpha":0.7,"dola_beta":0.2,"fuse_group":1,"fuse_k":2,"fuse_mode":4}'
    assert_equal(_parse(armed, s1b), String(""))
    assert_equal(len(s1b.logit_bias_ids), 2)
    assert_equal(s1b.logit_bias_ids[1], 7)
    assert_equal(s1b.logit_bias_vals[0], Float64(-100))
    assert_equal(s1b.logit_bias_vals[1], Float64(2.5))
    assert_equal(s1b.typical_p, Float64(0.9))
    assert_equal(s1b.top_n_sigma, Float64(1.5))
    assert_equal(s1b.dynatemp_exponent, Float64(2))
    assert_equal(s1b.dry_allowed_length, 3)
    assert_equal(s1b.dry_penalty_last_n, 4096)
    assert_equal(len(s1b.dry_breakers), 3)
    assert_equal(s1b.dry_breakers[0], String("\n"))
    assert_equal(s1b.dry_breakers[2], String("A"))
    assert_equal(s1b.xtc_threshold, Float64(0.2))
    assert_equal(s1b.psv_seed, UInt64(42))
    assert_equal(s1b.dola_layer, 12)
    assert_equal(s1b.fuse_mode, 4)

    var bad = List[String]()
    bad.append(base + ',"typical_p":0}')
    bad.append(base + ',"typical_p":1.5}')
    bad.append(base + ',"top_n_sigma":-1}')
    bad.append(base + ',"dynatemp_exponent":0}')
    bad.append(base + ',"dry_base":0.5}')
    bad.append(base + ',"dry_allowed_length":0}')
    bad.append(base + ',"xtc_probability":1.5}')
    bad.append(base + ',"xtc_threshold":0.6}')
    bad.append(base + ',"psv_scale":-1}')
    bad.append(base + ',"dola_layer":-2}')
    bad.append(base + ',"dola_beta":1}')
    bad.append(base + ',"logit_bias":[[1,101]]}')
    bad.append(base + ',"logit_bias":[[1]]}')
    bad.append(base + ',"logit_bias":[[-1,5]]}')
    bad.append(base + ',"dry_sequence_breakers":["12345678901234567"]}')
    bad.append(base + ',"fuse_group":1,"fuse_k":2,"fuse_mode":5}')
    var keys = List[String]()
    for k in ["typical_p", "typical_p", "top_n_sigma", "dynatemp_exponent", "dry_base", "dry_allowed_length", "xtc_probability", "xtc_threshold", "psv_scale", "dola_layer", "dola_beta", "logit_bias", "logit_bias", "logit_bias", "dry_sequence_breakers", "fuse_mode"]:
        keys.append(String(k))
    for k in range(len(bad)):
        var sb = default_sample_params()
        var e = _parse(bad[k], sb)
        assert_equal(e.find(keys[k]) >= 0, True)
    var many = base + ',"logit_bias":['
    for k in range(257):
        many += ("," if k > 0 else "") + "[" + String(k) + ",1]"
    var sm = default_sample_params()
    assert_equal(_parse(many + "]}", sm).find("256") >= 0, True)

    print("PASS")


def _parse(line: String, mut sample: SampleParams) -> String:
    var id = 0
    var prompt = List[Int]()
    var n = 0
    var spec = False
    var has_spec = False
    var stop = List[List[Int]]()
    var ckpt = List[Int]()
    var state_save = String("")
    var state_load = String("")
    var state_prefix = False
    var sm_path = String("")
    var sv_path = String("")
    var s_positions = 0
    var s_now_s = Int64(0)
    return parse_request(line, id, prompt, n, spec, has_spec, stop, ckpt, sample, state_save, state_load, state_prefix, sm_path, sv_path, s_positions, s_now_s)
