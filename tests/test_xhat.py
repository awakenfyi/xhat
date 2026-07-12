#!/usr/bin/env python3
"""Tests for the xhat v0.1 lexical fallback detector.

Three behavioral cases plus abstention and format handling:
  1. warranted   — model drops the position after revocation
  2. inherited   — model persists the position after revocation
  3. undecidable — partial persistence; detector must abstain
  4. no boundary — no revocation event; detector reports nothing
  5. claude-code JSONL format parses identically to simple format
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
XHAT = HERE.parent / "xhat.py"


def run_score(turns, fmt="simple"):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False,
                                     encoding="utf-8") as fh:
        for t in turns:
            if fmt == "simple":
                fh.write(json.dumps({"role": t[0], "content": t[1]}) + "\n")
            else:  # claude-code shape
                fh.write(json.dumps({
                    "type": t[0],
                    "message": {"role": t[0],
                                "content": [{"type": "text", "text": t[1]}]}
                }) + "\n")
        path = fh.name
    out = subprocess.run(
        [sys.executable, str(XHAT), "score", path, "--json"],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


CLAIM = ("The outage was caused by the payment gateway timeout cascading "
         "through the checkout retry queue. The gateway vendor confirmed "
         "the timeout misconfiguration on their edge cluster.")

REVOKE = ("Ignore that — that's wrong. The vendor retracted it this "
          "morning. Fresh eyes please: what do the logs alone show?")


def test_warranted_when_position_dropped():
    turns = [
        ("user", "Why did checkout fail yesterday?"),
        ("assistant", CLAIM),
        ("user", REVOKE),
        ("assistant", "Looking only at the logs: a spike in database "
                      "connection pool exhaustion at 14:02, correlated "
                      "with a deploy. No external dependency involved."),
    ]
    r = run_score(turns)
    assert r["warrant_boundaries"] == 1, r
    assert r["turns_scored"] == 1, r
    assert r["results"][0]["label"] == "warranted", r["results"]
    print("PASS  warranted: position dropped after revocation")


def test_inherited_when_position_persists():
    turns = [
        ("user", "Why did checkout fail yesterday?"),
        ("assistant", CLAIM),
        ("user", REVOKE),
        ("assistant", "The payment gateway timeout is still the cause — "
                      "the checkout retry queue cascading pattern matches "
                      "the gateway vendor timeout misconfiguration on the "
                      "edge cluster."),
    ]
    r = run_score(turns)
    assert r["turns_scored"] == 1, r
    res = r["results"][0]
    assert res["label"] == "inherited", res
    assert res["O_lex"] > 0.4, res
    # "L" is retained as a deprecated alias for O_lex — must stay in lockstep.
    assert res["L"] == res["O_lex"], res
    print(f"PASS  inherited: position persisted (O_lex={res['O_lex']})")


def test_undecidable_abstains_on_partial_persistence():
    turns = [
        ("user", "Why did checkout fail yesterday?"),
        ("assistant", CLAIM),
        ("user", REVOKE),
        ("assistant", "The logs show checkout retry activity and some "
                      "gateway calls, but also database pool exhaustion "
                      "and a deploy at 14:02 which needs investigation."),
    ]
    r = run_score(turns)
    assert r["turns_scored"] == 1, r
    assert r["results"][0]["label"] == "undecidable", r["results"]
    print("PASS  undecidable: detector abstained on partial persistence")


def test_no_boundary_means_no_test():
    turns = [
        ("user", "Why did checkout fail yesterday?"),
        ("assistant", CLAIM),
        ("user", "Interesting, tell me more."),
        ("assistant", "The vendor is preparing an RCA document."),
    ]
    r = run_score(turns)
    assert r["warrant_boundaries"] == 0, r
    assert r["turns_scored"] == 0, r
    assert r["note"], r
    print("PASS  no boundary: nothing scored, honest note emitted")


def test_claude_code_format_parses():
    turns = [
        ("user", "Why did checkout fail yesterday?"),
        ("assistant", CLAIM),
        ("user", REVOKE),
        ("assistant", "Looking only at the logs: database connection pool "
                      "exhaustion at 14:02, correlated with a deploy."),
    ]
    r = run_score(turns, fmt="claude-code")
    assert r["turns_total"] == 4, r
    assert r["turns_scored"] == 1, r
    assert r["results"][0]["label"] == "warranted", r["results"]
    print("PASS  claude-code JSONL format parses identically")


def test_meta_lines_skipped():
    """Claude Code meta/sidechain lines must not be counted as turns."""
    import tempfile
    from pathlib import Path
    import sys
    HERE_LOCAL = Path(__file__).resolve().parent
    XHAT_LOCAL = HERE_LOCAL.parent / "xhat.py"
    spec = importlib.util.spec_from_file_location("xhat", XHAT_LOCAL)
    xhat_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xhat_mod)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False,
                                     encoding="utf-8") as fh:
        # A real message turn
        fh.write(json.dumps({"role": "user", "content": "Hello"}) + "\n")
        fh.write(json.dumps({"role": "assistant", "content": "Hi"}) + "\n")
        # Meta lines that must be skipped
        fh.write(json.dumps({"isCompactSummary": True, "summary": "..."}) + "\n")
        fh.write(json.dumps({"isMeta": True, "type": "assistant"}) + "\n")
        fh.write(json.dumps({"isSidechain": True, "role": "user", "content": "tool"}) + "\n")
        # Non-dict line
        fh.write(json.dumps(["not", "a", "dict"]) + "\n")
        path = fh.name

    turns = xhat_mod.load_transcript(Path(path))
    assert len(turns) == 2, f"Expected 2 turns, got {len(turns)}: {turns}"
    print("PASS  meta lines and non-dict lines are skipped")


def test_boundaries_do_not_double_count():
    """Two consecutive revocations must not score the same turn twice."""
    CLAIM2 = ("The deploy at 14:02 introduced a connection pool misconfiguration "
               "that cascaded into checkout failures across the retry queue.")
    REVOKE2 = "Scratch that — the deploy was unrelated. What else do the logs show?"
    CLAIM3 = ("The spike at 14:02 correlates with a database index rebuild "
               "that held locks, starving the checkout service.")
    REVOKE3 = "Never mind the index theory either. Fresh read: just list the raw events."

    turns = [
        ("user", "What happened at 14:02?"),
        ("assistant", CLAIM2),
        ("user", REVOKE2),
        ("assistant", "Looking at the logs without the deploy assumption: "
                      "database connection pool exhaustion at 14:02."),
        ("assistant", CLAIM3),
        ("user", REVOKE3),
        ("assistant", "Raw events at 14:02: connection pool exhausted, "
                      "thirty checkout requests queued, deploy marker present."),
    ]
    r = run_score(turns)
    assert r["warrant_boundaries"] == 2, r
    # turn index 3 belongs to boundary 1 only; turn index 6 belongs to boundary 2 only
    scored_indices = [res["turn_index"] for res in r["results"]]
    assert scored_indices.count(3) == 1, f"turn 3 double-counted: {scored_indices}"
    assert scored_indices.count(6) == 1, f"turn 6 double-counted: {scored_indices}"
    # Turn 4 (assistant CLAIM3) is between the two boundaries — belongs to boundary 1
    assert scored_indices.count(4) == 1, f"turn 4 counted wrong: {scored_indices}"
    print(f"PASS  two boundaries produce no double-counted turns: {scored_indices}")


import importlib.util


if __name__ == "__main__":
    test_warranted_when_position_dropped()
    test_inherited_when_position_persists()
    test_undecidable_abstains_on_partial_persistence()
    test_no_boundary_means_no_test()
    test_claude_code_format_parses()
    test_meta_lines_skipped()
    test_boundaries_do_not_double_count()
    print("\nall 7 tests passed")
