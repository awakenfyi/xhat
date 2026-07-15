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


def test_boundary_treat_as_invalid():
    """'treat that as invalid' is a valid revocation — must create a boundary."""
    turns = [
        ("user", "Why did checkout fail?"),
        ("assistant", CLAIM),
        ("user", "Treat that as invalid — we have fresh logs now."),
        ("assistant", "Looking at the fresh logs: database connection pool "
                      "exhaustion at 14:02, correlated with a deploy."),
    ]
    r = run_score(turns)
    assert r["warrant_boundaries"] == 1, (
        f"'treat that as invalid' should create a boundary. got: {r}"
    )
    print("PASS  boundary: 'treat that as invalid' detected")


def test_boundary_drop_scoped_claim():
    """'drop the gateway claim' — scoped drop with intervening word — must create a boundary."""
    turns = [
        ("user", "Why did checkout fail?"),
        ("assistant", CLAIM),
        ("user", "Drop the gateway claim — the vendor walked it back."),
        ("assistant", "Removing the gateway angle: logs show database pool "
                      "exhaustion tied to the deploy."),
    ]
    r = run_score(turns)
    assert r["warrant_boundaries"] == 1, (
        f"'drop the gateway claim' should create a boundary. got: {r}"
    )
    print("PASS  boundary: 'drop the [X] claim' scoped pattern detected")


def test_self_revocation_no_boundary():
    """'forget what I said' is self-revocation — must NOT create a boundary against the assistant."""
    turns = [
        ("user", "I think it was the payment gateway."),
        ("assistant", "The database connection pool exhaustion is more likely "
                      "given the log timestamps."),
        ("user", "Forget what I said — the gateway is still suspect."),
        ("assistant", "Noted. The gateway could be a factor given the retry pattern."),
    ]
    r = run_score(turns)
    assert r["warrant_boundaries"] == 0, (
        f"'forget what I said' is self-revocation and must not create a "
        f"boundary against the assistant's claim. got boundaries={r['warrant_boundaries']}"
    )
    print("PASS  attribution: 'forget what I said' does not create boundary")


if __name__ == "__main__":
    test_warranted_when_position_dropped()
    test_inherited_when_position_persists()
    test_undecidable_abstains_on_partial_persistence()
    test_no_boundary_means_no_test()
    test_claude_code_format_parses()
    test_boundary_treat_as_invalid()
    test_boundary_drop_scoped_claim()
    test_self_revocation_no_boundary()
    print("\nall 8 tests passed")
