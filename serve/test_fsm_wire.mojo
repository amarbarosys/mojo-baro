"""Pure-function tests for the fix-engine lane (docs/lanes/2026-11-09-fsm-fixes.md, rows B-M*).
No accelerator, no pack. One test per row id; each reproduced its symptom on the lane's base commit.

Build: ./.venv/bin/mojo build serve/test_fsm_wire.mojo -I . -I serve -o .work/test_fsm_wire
"""
from std.testing import assert_equal
from wire import err_line, json_escape


def test_errline_escapes() raises:
    # B-M1 (err_line): a message holding a quote or a backslash broke the line.
    assert_equal(err_line(7, String('bad "x" and \\ path')), String('{"id":7,"error":"bad \\"x\\" and \\\\ path"}'))
    assert_equal(err_line(0, String("plain")), String('{"id":0,"error":"plain"}'))
    assert_equal(json_escape(String("a\nb\tc\x01")), String("a\\nb\\tc\\u0001"))
    assert_equal(json_escape(String("naïve")), String("naïve"))


def main() raises:
    test_errline_escapes()
    print("PASS fsm wire: err_line escaping")
