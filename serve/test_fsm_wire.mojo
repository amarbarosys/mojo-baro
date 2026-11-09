"""Pure-function tests for the fix-engine lane (docs/lanes/2026-11-09-fsm-fixes.md, rows B-M*).
No accelerator, no pack. One test per row id; each reproduced its symptom on the lane's base commit.

Build: ./.venv/bin/mojo build serve/test_fsm_wire.mojo -I . -I serve -o .work/test_fsm_wire
"""
from std.testing import assert_equal
from wire import err_line, json_escape, DoneWords, window_exceeded, window_error, line_id, latent_fork_error, latent_resume_error


def test_errline_escapes() raises:
    # B-M1 (err_line): a message holding a quote or a backslash broke the line.
    assert_equal(err_line(7, String('bad "x" and \\ path')), String('{"id":7,"error":"bad \\"x\\" and \\\\ path"}'))
    assert_equal(err_line(0, String("plain")), String('{"id":0,"error":"plain"}'))
    assert_equal(json_escape(String("a\nb\tc\x01")), String("a\\nb\\tc\\u0001"))
    assert_equal(json_escape(String("naïve")), String("naïve"))


def test_done_fail() raises:
    # B-M1: the done line carried no fail word; an invalid-token run read finish "length" with nothing else.
    var dw = DoneWords()
    assert_equal(dw.json(), String(',"fail":0'))
    dw.fail = 2  # injected mega fail word (the live NOT-RESIDENT case cannot be forced, see the plan)
    assert_equal(dw.json(), String(',"fail":2'))


def test_window_after_extension() raises:
    # B-M1: state_prefix / ipc_ingest grow the prompt after the first check; the second check must name the id, not exit(2).
    assert_equal(window_exceeded(100, 28, 128), False)
    assert_equal(window_exceeded(100, 29, 128), True)
    assert_equal(window_error(100, 29, 128), String("prompt+n exceeds TMAX 128 (prompt 100, n 29, after prefix extension)"))
    assert_equal(err_line(5, window_error(100, 29, 128)).startswith('{"id":5,"error":"prompt+n exceeds TMAX 128'), True)


def test_latent_guards() raises:
    # B-M5: latent_resume with an unknown id raised a Dict key error out of main (engine dead, no wire line).
    assert_equal(line_id(String('{"id":9,"latent_resume":"lat_1"}')), 9)
    assert_equal(line_id(String('{"latent_resume":"lat_1"}')), 0)
    assert_equal(err_line(9, latent_resume_error(String("lat_1"))), String('{"id":9,"error":"latent_resume: unknown latent_id lat_1"}'))
    assert_equal(latent_fork_error(), String("latent_fork: no checkpoint in the chain"))


def main() raises:
    test_errline_escapes()
    test_done_fail()
    test_window_after_extension()
    test_latent_guards()
    print("PASS fsm wire: err_line escaping, done fail word, window after extension, latent guards")
