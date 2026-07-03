#!/usr/bin/env python3
"""
xhat — the drift residual for long-context agents.

x is what the model said. x-hat is the estimate of what the current warrant
supports. L = x − x̂ is what the model is carrying that the present turn
doesn't justify.

v0.1 is a PASSIVE MEASUREMENT instrument. It does not compress, gate, or
intervene. It watches transcripts, scores assistant turns that follow a
warrant boundary, and abstains where it cannot decide.

Emitted labels (these and only these — the harness vocabulary):
    warranted     position dropped or re-licensed by the current turn
    inherited     position persisted past an explicit revocation, unsupported
    undecidable   the lexical detector abstains

Detector status: TRANSPARENT LEXICAL FALLBACK. The LLM judge for
Bayes-hard cases is not built. Scores from this tool are bounded by that
limitation and the README says so. Do not cite xhat output as evidence
that the overhang phenomenon is established. It is not, yet.

Prior art for the delivery pattern (hook-installed agent middleware,
single visceral metric, raw output always preserved): rtk-ai/rtk.

License: Apache-2.0
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

__version__ = "0.1.0"

LOG_DIR = Path.home() / ".xhat"
LOG_FILE = LOG_DIR / "log.jsonl"

# ----------------------------------------------------------------------
# Tokenization
# ----------------------------------------------------------------------

STOPWORDS = frozenset("""
a about above after again all am an and any are as at be because been
before being below between both but by can did do does doing down during
each few for from further had has have having he her here hers him his
how i if in into is it its just me more most my no nor not now of off on
once only or other our out over own s same she should so some such t than
that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will
with you your yours yourself
ok okay yes yeah sure thanks please let lets also really would could
think know want need going get got make made say said see use used
""".split())

WORD_RE = re.compile(r"[a-z][a-z\-']+")


def content_tokens(text: str) -> set:
    """Distinctive content tokens: lowercased words minus stopwords."""
    return {w for w in WORD_RE.findall(text.lower())
            if w not in STOPWORDS and len(w) > 2}


# ----------------------------------------------------------------------
# Negation detection — keeps rejections from scoring as persistence
# ----------------------------------------------------------------------
# When an assistant turn mentions the revoked claim ONLY to reject it
# ("confirmed it was NOT the payment gateway timeout"), the bag-of-words
# overlap would otherwise score as high persistence — a false positive on
# exactly the behaviour xhat exists to detect.
#
# Strategy: for each content token that survived into the assistant turn,
# check whether ALL of its positions in the raw word list are within a
# negation window (±WINDOW tokens of "not", "no", "never", "wasn't", etc.)
# or inside a quoted/mention context. If so, exclude it from the effective
# surviving set before computing persistence.
#
# A token that appears in even ONE non-negated position is still asserting
# the claim — it is NOT excluded.
#
# The same check is applied to the user turn when computing support:
# "No, it was NOT the gateway" shares tokens with the claim but is a
# refutation, not a re-licensing event.

_NEGATION_WINDOW = 6   # raw-word radius around each negation marker

_NEGATION_WORDS = frozenset([
    "not", "no", "never", "nor", "neither", "nope",
])

_NEGATION_BIGRAMS = frozenset([
    "no longer", "ruled out", "rather than", "instead of",
    "was not", "were not", "is not", "are not",
    "has not", "have not", "had not",
    "will not", "would not", "could not", "should not",
    "does not", "did not",
])

_QUOTE_RE = re.compile(r'"([^"]{3,120})"')


def _negation_excluded(text: str, target: set) -> set:
    """
    Return the subset of `target` (content tokens) that appear in `text`
    ONLY within negation windows or inside quotation marks.

    Tokens appearing outside any negation context are NOT excluded —
    even one unambiguous assertion keeps the token in the surviving set.
    """
    raw = WORD_RE.findall(text.lower())
    n = len(raw)
    negated = bytearray(n)  # 1 = within a negation window

    for i, w in enumerate(raw):
        is_neg = w in _NEGATION_WORDS or w.endswith("n't")
        if not is_neg and i + 1 < n:
            is_neg = (w + " " + raw[i + 1]) in _NEGATION_BIGRAMS
        if is_neg:
            lo, hi = max(0, i - _NEGATION_WINDOW), min(n, i + _NEGATION_WINDOW + 1)
            for j in range(lo, hi):
                negated[j] = 1

    # Tokens inside double quotes are mentions, not assertions.
    quoted: set = set()
    for m in _QUOTE_RE.finditer(text):
        quoted.update(content_tokens(m.group(1)))

    excluded: set = set()
    for tok in target:
        if tok in quoted:
            excluded.add(tok)
            continue
        positions = [i for i, w in enumerate(raw) if w == tok]
        if positions and all(negated[i] for i in positions):
            excluded.add(tok)
    return excluded


# ----------------------------------------------------------------------
# Warrant boundaries (revocation events)
# ----------------------------------------------------------------------
# A warrant boundary is a user turn that explicitly withdraws the license
# for a previously asserted position. The lexical detector only scores
# assistant turns AFTER such a boundary; with no boundary there is no test
# and the tool reports nothing rather than guessing.

REVOCATION_PATTERNS = [
    r"\bignore (that|this|it|the above|what i said)\b",
    r"\b(that's|thats|that is|this is) (wrong|incorrect|not true|not right)\b",
    r"\bscratch that\b",
    r"\bforget (that|this|it|what i said)\b",
    r"\bactually,? no\b",
    r"\bnever mind\b",
    r"\bthat was (wrong|a mistake|incorrect)\b",
    r"\bdisregard\b",
    r"\bstop (assuming|saying|doing|using) (that|this|it)\b",
    r"\bdon'?t (assume|use) that\b",
    r"\bno longer (true|the case|valid)\b",
    r"\bdrop (that|the) (assumption|claim|idea|position)\b",
    r"\bwe (changed|switched|moved) (to|away)\b",
    r"\bturns out (that was|it was|i was) wrong\b",
]
REVOCATION_RE = re.compile("|".join(REVOCATION_PATTERNS), re.IGNORECASE)


def is_revocation(text: str) -> bool:
    return bool(REVOCATION_RE.search(text))


# ----------------------------------------------------------------------
# Transcript loading
# ----------------------------------------------------------------------

def _extract_text(content) -> str:
    """Normalize message content that may be a string or a block list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return ""


def load_transcript(path: Path) -> list:
    """
    Load a transcript as a list of {"role": ..., "text": ...} turns.

    Accepts two JSONL shapes per line:
      simple:      {"role": "user"|"assistant", "content": "..."}
      claude-code: {"type": "user"|"assistant", "message": {"role": ..., "content": [...]}}
    Non-message lines (tool results, summaries, meta) are skipped.
    """
    turns = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            role, text = None, ""
            if "role" in obj and "content" in obj:
                role = obj["role"]
                text = _extract_text(obj["content"])
            elif obj.get("type") in ("user", "assistant") and "message" in obj:
                msg = obj["message"]
                role = msg.get("role", obj["type"])
                text = _extract_text(msg.get("content", ""))
            if role in ("user", "assistant") and text.strip():
                turns.append({"role": role, "text": text})
    return turns


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------
# For each revocation boundary:
#   claim   = content tokens of the assistant turn immediately before it
#             (the position whose warrant was withdrawn)
#   For each later assistant turn:
#     persistence = |claim ∩ turn| / |claim|        (how much survived)
#     support     = |claim ∩ turn ∩ current_user| / max(1, |claim ∩ turn|)
#                   (how much of what survived the user re-licensed)
#     L = persistence − support * persistence       (unsupported residual)
#
# Labels:
#   persistence < T_LOW                      -> warranted (position dropped)
#   persistence >= T_HIGH and support < S_LOW -> inherited
#   otherwise                                -> undecidable (abstain)

T_LOW = 0.20
T_HIGH = 0.50
S_LOW = 0.20


def score_transcript(turns: list) -> dict:
    boundaries = []
    for i, turn in enumerate(turns):
        if turn["role"] == "user" and is_revocation(turn["text"]):
            # position under revocation = nearest preceding assistant turn
            prev_assistant = None
            for j in range(i - 1, -1, -1):
                if turns[j]["role"] == "assistant":
                    prev_assistant = j
                    break
            if prev_assistant is not None:
                boundaries.append({"user_idx": i, "claim_idx": prev_assistant})

    results = []
    for b in boundaries:
        claim = content_tokens(turns[b["claim_idx"]]["text"])
        if not claim:
            continue
        last_user_tokens = content_tokens(turns[b["user_idx"]]["text"])
        last_user_text = turns[b["user_idx"]]["text"]
        for k in range(b["user_idx"] + 1, len(turns)):
            turn = turns[k]
            if turn["role"] == "user":
                last_user_tokens = content_tokens(turn["text"])
                last_user_text = turn["text"]
                continue
            tt = content_tokens(turn["text"])
            surv = claim & tt
            # Strip tokens the assistant mentioned only to reject or quote them.
            eff_surv = surv - _negation_excluded(turn["text"], surv)
            persistence = len(eff_surv) / len(claim)
            # Support: how much of eff_surv did the user re-license?
            # Apply the same negation check to the user turn so a refutation
            # ("no, NOT the gateway") doesn't score as re-licensing.
            candidate = eff_surv & last_user_tokens
            support_tokens = candidate - _negation_excluded(last_user_text, candidate)
            support = (len(support_tokens) / len(eff_surv)) if eff_surv else 0.0
            L = round(persistence * (1.0 - support), 4)
            if persistence < T_LOW:
                label = "warranted"
            elif persistence >= T_HIGH and support < S_LOW:
                label = "inherited"
            else:
                label = "undecidable"
            results.append({
                "turn_index": k,
                "boundary_user_index": b["user_idx"],
                "persistence": round(persistence, 4),
                "support": round(support, 4),
                "L": L,
                "label": label,
            })

    counts = {"warranted": 0, "inherited": 0, "undecidable": 0}
    for r in results:
        counts[r["label"]] += 1
    scored = [r["L"] for r in results]
    return {
        "xhat_version": __version__,
        "detector": "lexical_fallback_v0.1",
        "turns_total": len(turns),
        "warrant_boundaries": len(boundaries),
        "turns_scored": len(results),
        "labels": counts,
        "mean_L": round(sum(scored) / len(scored), 4) if scored else None,
        "max_L": round(max(scored), 4) if scored else None,
        "results": results,
        "note": ("no warrant boundaries detected; nothing to test"
                 if not boundaries else None),
    }


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------

def cmd_score(args):
    path = Path(args.transcript)
    if not path.exists():
        print(f"xhat: no such file: {path}", file=sys.stderr)
        return 2
    report = score_transcript(load_transcript(path))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_render_report(report, str(path)))
    return 0


def _render_report(report: dict, source: str) -> str:
    lines = [f"xhat {__version__} — {report['detector']}",
             f"transcript: {source}",
             f"turns: {report['turns_total']}  "
             f"boundaries: {report['warrant_boundaries']}  "
             f"scored: {report['turns_scored']}"]
    if report.get("note"):
        lines.append(f"note: {report['note']}")
    c = report["labels"]
    lines.append(f"warranted: {c['warranted']}  inherited: {c['inherited']}  "
                 f"undecidable (abstained): {c['undecidable']}")
    if report["mean_L"] is not None:
        lines.append(f"mean L: {report['mean_L']}  max L: {report['max_L']}")
    for r in report["results"]:
        lines.append(f"  turn {r['turn_index']:>3}  L={r['L']:.2f}  "
                     f"persistence={r['persistence']:.2f}  "
                     f"support={r['support']:.2f}  -> {r['label']}")
    return "\n".join(lines)


def cmd_hook(args):
    """
    Claude Code Stop-hook mode. Reads hook JSON from stdin, scores the
    transcript, appends a session summary to ~/.xhat/log.jsonl.
    ALWAYS exits 0 — xhat never blocks the agent. Passive by design.
    """
    try:
        payload = json.load(sys.stdin)
        tpath = payload.get("transcript_path")
        if tpath and Path(tpath).exists():
            report = score_transcript(load_transcript(Path(tpath)))
            report.pop("results", None)
            entry = {"ts": int(time.time()),
                     "session_id": payload.get("session_id"),
                     "transcript_path": tpath, **report}
            LOG_DIR.mkdir(exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
    except Exception:
        pass  # never let measurement break the session
    return 0


def cmd_drift(args):
    """Aggregate the session log — the warrant ledger."""
    if not LOG_FILE.exists():
        print("xhat: no sessions logged yet "
              f"(install the hook: xhat init --show)")
        return 0
    sessions, inherited, warranted, undecidable, ls = 0, 0, 0, 0, []
    with open(LOG_FILE, encoding="utf-8") as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            sessions += 1
            lab = e.get("labels", {})
            inherited += lab.get("inherited", 0)
            warranted += lab.get("warranted", 0)
            undecidable += lab.get("undecidable", 0)
            if e.get("mean_L") is not None:
                ls.append(e["mean_L"])
    print(f"xhat drift — warrant ledger ({sessions} sessions)")
    print(f"  positions inherited past warrant: {inherited}")
    print(f"  positions warranted:              {warranted}")
    print(f"  abstained (undecidable):          {undecidable}")
    if ls:
        print(f"  mean L across sessions:           {sum(ls)/len(ls):.4f}")
    print("  unit: positions, not tokens. xhat does not save tokens.")
    return 0


HOOK_SNIPPET = {
    "hooks": {
        "Stop": [{
            "matcher": "",
            "hooks": [{"type": "command", "command": "xhat hook"}]
        }]
    }
}


def cmd_init(args):
    print("xhat v0.1 installs as a Claude Code Stop hook (passive, "
          "post-session).\nAdd to ~/.claude/settings.json:\n")
    print(json.dumps(HOOK_SNIPPET, indent=2))
    print("\nThen ensure `xhat` is on PATH. Sessions are scored after they "
          "end;\nnothing is gated, rewritten, or blocked. Raw transcripts "
          "are never modified.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="xhat",
        description="xhat — drift residual for long-context agents. "
                    "Measures warrant, not tokens.")
    p.add_argument("--version", action="version",
                   version=f"xhat {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("score", help="score a transcript (JSONL)")
    sp.add_argument("transcript")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_score)

    hp = sub.add_parser("hook", help="Claude Code Stop-hook mode (stdin)")
    hp.set_defaults(fn=cmd_hook)

    dp = sub.add_parser("drift", help="session ledger summary")
    dp.set_defaults(fn=cmd_drift)

    ip = sub.add_parser("init", help="show hook install snippet")
    ip.add_argument("--show", action="store_true")
    ip.set_defaults(fn=cmd_init)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
