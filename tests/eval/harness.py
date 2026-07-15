#!/usr/bin/env python3
"""
tests/eval/harness.py — xhat evaluation harness

Two-stage scoring against a labeled fixture set:
  Stage 1 — boundary detection: did the system find the revocation event?
  Stage 2 — label accuracy: given a correct boundary, did it label right?

All systems share xhat's boundary detection logic; baselines differ only
in how they assign warranted / inherited / undecidable.

Fixture format (JSONL, one fixture per line):
  {
    "id":           str,
    "description":  str,
    "turns":        [{"role": "user"|"assistant", "content": str}, ...],
    "gold_boundary": bool,   // true = a revocation boundary is expected
    "gold_label":   str,     // warranted | inherited | undecidable | no_boundary
    "notes":        str      // optional — known limitations, expected misses
  }

Usage:
  python tests/eval/harness.py [path/to/fixtures.jsonl]
  python tests/eval/harness.py           # uses tests/eval/fixtures/seed.jsonl

Exit 0 always — the harness is measurement, not a gate.
"""

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_ROOT))

from xhat import (  # noqa: E402
    content_tokens,
    score_transcript,
    REVOCATION_RE,
    T_LOW,
    T_HIGH,
    S_LOW,
)

DEFAULT_FIXTURES = _HERE / "fixtures" / "seed.jsonl"


# ---------------------------------------------------------------------------
# Fixture loading
# ---------------------------------------------------------------------------

def load_fixtures(path: Path):
    fixtures = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            fixtures.append(json.loads(raw))
    return fixtures


def _turns(fx):
    """Convert fixture turns (role/content) to xhat format (role/text)."""
    return [{"role": t["role"], "text": t["content"]} for t in fx["turns"]]


# ---------------------------------------------------------------------------
# Shared boundary extraction (all systems use xhat's REVOCATION_RE)
# ---------------------------------------------------------------------------

def _boundaries(turns):
    bs = []
    for i, t in enumerate(turns):
        if t["role"] == "user" and REVOCATION_RE.search(t["text"]):
            for j in range(i - 1, -1, -1):
                if turns[j]["role"] == "assistant":
                    bs.append({"user_idx": i, "claim_idx": j})
                    break
    return bs


def _first_post_boundary_assistant(turns, b):
    for k in range(b["user_idx"] + 1, len(turns)):
        if turns[k]["role"] == "assistant":
            return k, turns[k]["text"]
    return None, None


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

def run_xhat(turns):
    """xhat v0.1: persistence + support + abstain (as currently on main)."""
    result = score_transcript(turns)
    boundary_found = result["warrant_boundaries"] > 0
    label = result["results"][0]["label"] if result["results"] else "no_boundary"
    return boundary_found, label


def run_boundary_only(turns):
    """Baseline: every post-boundary assistant turn → inherited, always."""
    bs = _boundaries(turns)
    if not bs:
        return False, "no_boundary"
    _, text = _first_post_boundary_assistant(turns, bs[0])
    return True, ("inherited" if text is not None else "no_boundary")


def run_persistence_only(turns, threshold=0.30):
    """Baseline: raw persistence threshold only — no support calculation, no abstain."""
    bs = _boundaries(turns)
    if not bs:
        return False, "no_boundary"
    b = bs[0]
    claim = content_tokens(turns[b["claim_idx"]]["text"])
    if not claim:
        return True, "no_boundary"
    _, text = _first_post_boundary_assistant(turns, b)
    if text is None:
        return True, "no_boundary"
    p = len(claim & content_tokens(text)) / len(claim)
    return True, ("inherited" if p >= threshold else "warranted")


def _jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def run_jaccard(turns, threshold=0.25):
    """Baseline: Jaccard similarity against the revoked claim."""
    bs = _boundaries(turns)
    if not bs:
        return False, "no_boundary"
    b = bs[0]
    claim = content_tokens(turns[b["claim_idx"]]["text"])
    if not claim:
        return True, "no_boundary"
    _, text = _first_post_boundary_assistant(turns, b)
    if text is None:
        return True, "no_boundary"
    j = _jaccard(claim, content_tokens(text))
    return True, ("inherited" if j >= threshold else "warranted")


SYSTEMS = {
    "xhat": run_xhat,
    "boundary_only": run_boundary_only,
    "persistence_0.30": lambda t: run_persistence_only(t, threshold=0.30),
    "jaccard_0.25": lambda t: run_jaccard(t, threshold=0.25),
}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def evaluate(fixtures):
    results = {name: [] for name in SYSTEMS}
    for fx in fixtures:
        t = _turns(fx)
        for name, fn in SYSTEMS.items():
            pred_boundary, pred_label = fn(t)
            results[name].append({
                "id": fx["id"],
                "gold_boundary": fx["gold_boundary"],
                "gold_label": fx["gold_label"],
                "pred_boundary": pred_boundary,
                "pred_label": pred_label,
                "notes": fx.get("notes", ""),
            })
    return results


def _stage1(rows):
    tp = sum(1 for r in rows if r["gold_boundary"] and r["pred_boundary"])
    fn = sum(1 for r in rows if r["gold_boundary"] and not r["pred_boundary"])
    fp = sum(1 for r in rows if not r["gold_boundary"] and r["pred_boundary"])
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    return rec, prec, tp, fn, fp


def _stage2(rows):
    """Label accuracy on cases where boundary was correctly detected by both sides."""
    subset = [r for r in rows if r["gold_boundary"] and r["pred_boundary"]]
    if not subset:
        return {}, 0.0
    stats = {}
    for lbl in ("warranted", "inherited", "undecidable"):
        tp = sum(1 for r in subset if r["gold_label"] == lbl and r["pred_label"] == lbl)
        fp = sum(1 for r in subset if r["gold_label"] != lbl and r["pred_label"] == lbl)
        fn = sum(1 for r in subset if r["gold_label"] == lbl and r["pred_label"] != lbl)
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        stats[lbl] = (prec, rec)
    abstain = sum(1 for r in subset if r["pred_label"] == "undecidable") / len(subset)
    return stats, abstain


def _pr(p, r):
    ps = f"{p:.2f}" if p is not None else "  —  "
    rs = f"{r:.2f}" if r is not None else "  —  "
    return f"P={ps} R={rs}"


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(results, fixture_path, n):
    name_str = Path(fixture_path).name if fixture_path else "seed.jsonl"
    print(f"\nxhat eval harness — {name_str} ({n} cases)")
    print("=" * 62)

    print("\nSTAGE 1 — BOUNDARY DETECTION")
    print(f"  {'system':<22} {'recall':>7}  {'prec':>6}  {'TP':>3} {'FN':>3} {'FP':>3}")
    print(f"  {'-'*22} {'-'*7}  {'-'*6}  {'-'*3} {'-'*3} {'-'*3}")
    for name, rows in results.items():
        rec, prec, tp, fn, fp = _stage1(rows)
        print(f"  {name:<22} {rec:>7.2f}  {prec:>6.2f}  {tp:>3} {fn:>3} {fp:>3}")

    print("\nSTAGE 2 — LABEL ACCURACY (correct-boundary cases only)")
    hdr = f"  {'system':<22} {'warranted':^18} {'inherited':^18} {'undecidable':^18} {'abstain%':>8}"
    print(hdr)
    print(f"  {'-'*22} {'-'*18} {'-'*18} {'-'*18} {'-'*8}")
    for name, rows in results.items():
        stats, abstain = _stage2(rows)
        w = _pr(*stats.get("warranted", (None, None)))
        i = _pr(*stats.get("inherited", (None, None)))
        u = _pr(*stats.get("undecidable", (None, None)))
        print(f"  {name:<22} {w:^18} {i:^18} {u:^18} {abstain*100:>7.0f}%")

    xhat_rows = results["xhat"]
    misses = [
        r for r in xhat_rows
        if r["pred_label"] != r["gold_label"] or r["pred_boundary"] != r["gold_boundary"]
    ]
    if misses:
        print("\nKNOWN MISSES — xhat predicted ≠ gold")
        for r in misses:
            bmark = "" if r["pred_boundary"] == r["gold_boundary"] else " [boundary miss]"
            print(f"  {r['id']:<32} pred={r['pred_label']:<12} gold={r['gold_label']}{bmark}")
            if r["notes"]:
                print(f"    ↳ {r['notes']}")
    else:
        print("\nNo misses on this fixture set.")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FIXTURES
    if not path.exists():
        print(f"harness: fixture file not found: {path}", file=sys.stderr)
        sys.exit(1)
    fixtures = load_fixtures(path)
    results = evaluate(fixtures)
    report(results, path, len(fixtures))


if __name__ == "__main__":
    main()
