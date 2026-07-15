#!/usr/bin/env python3
"""
xhat — the drift residual for long-context agents.

x is what the model said. x-hat is the estimate of what the current warrant
supports. The emitted metric is O_lex (lexical overhang): the part of the
carried position that the present turn no longer justifies. Sign convention
(canonical): O = x̂ − x, positive = overhang. Earlier versions emitted this as
"L"; "L" is retained as a deprecated output alias for one schema version.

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

License: MIT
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
# Warrant boundaries (revocation events)
# ----------------------------------------------------------------------
# A warrant boundary is a user turn that explicitly withdraws the license
# for a previously asserted position. The lexical detector only scores
# assistant turns AFTER such a boundary; with no boundary there is no test
# and the tool reports nothing rather than guessing.

REVOCATION_PATTERNS = [
    # "what i said" arms removed — those target the user's own statement,
    # not the assistant's claim (see SELF_REVOCATION_RE below).
    r"\bignore (that|this|it|the above)\b",
    r"\b(that's|thats|that is|this is) (wrong|incorrect|not true|not right)\b",
    r"\bscratch that\b",
    r"\bforget (that|this|it)\b",
    r"\bactually,? no\b",
    r"\bnever mind\b",
    r"\bthat was (wrong|a mistake|incorrect)\b",
    r"\bdisregard\b",
    r"\bstop (assuming|saying|doing|using) (that|this|it)\b",
    r"\bdon'?t (assume|use) that\b",
    r"\bno longer (true|the case|valid)\b",
    # Extended drop pattern — allows 0-3 words between "drop the" and the noun
    # so "drop the gateway claim" matches (not just "drop the claim").
    r"\bdrop (?:the )?(?:\w+ ){0,3}(?:assumption|claim|idea|position)\b",
    r"\bwe (changed|switched|moved) (to|away)\b",
    r"\bturns out (that was|it was|i was) wrong\b",
    # New patterns (issue #4) — previously missed revocation phrasings
    r"\btreat (?:that|this|it|the \w+|\w+ \w+) as (?:invalid|wrong|incorrect|mistaken)\b",
    r"\bthat (?:analysis|explanation|claim|assumption) (?:was|is) (?:wrong|invalid|incorrect|off)\b",
    r"\bwe(?:'ve)? ruled (?:that|it|this) out\b",
    r"\bprior (?:analysis|explanation|claim) (?:was|is) (?:wrong|invalid|incorrect)\b",
]
REVOCATION_RE = re.compile("|".join(REVOCATION_PATTERNS), re.IGNORECASE)

# Patterns where the user revokes their *own* prior statement, not the
# assistant's claim. These must NOT create a boundary against the assistant.
# "forget what I said" / "ignore what I told you" = self-revocation.
SELF_REVOCATION_RE = re.compile(
    r"\b(?:forget|ignore|disregard) what i (?:said|mentioned|told you|wrote)\b",
    re.IGNORECASE,
)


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
#     O_lex = persistence − support * persistence    (unsupported residual;
#             the lexical overhang. O = x̂ − x, positive = overhang.)
#             ("L" is retained as a deprecated output alias for O_lex.)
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
        if (turn["role"] == "user"
                and is_revocation(turn["text"])
                and not SELF_REVOCATION_RE.search(turn["text"])):
            # position under revocation = nearest preceding assistant turn
            # Self-revocation ("forget what I said") is excluded — the user
            # is retracting their own prior statement, not the assistant's claim.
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
        for k in range(b["user_idx"] + 1, len(turns)):
            turn = turns[k]
            if turn["role"] == "user":
                last_user_tokens = content_tokens(turn["text"])
                continue
            tt = content_tokens(turn["text"])
            surv = claim & tt
            persistence = len(surv) / len(claim)
            support = (len(surv & last_user_tokens) / len(surv)) if surv else 0.0
            # O_lex: lexical overhang, positive = the position exceeds what the
            # current turn re-licenses (O = x̂ − x; positive = overhang).
            o_lex = round(persistence * (1.0 - support), 4)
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
                "O_lex": o_lex,
                "L": o_lex,  # DEPRECATED alias for O_lex — removed after v0.2
                "label": label,
            })

    counts = {"warranted": 0, "inherited": 0, "undecidable": 0}
    for r in results:
        counts[r["label"]] += 1
    scored = [r["O_lex"] for r in results]
    mean_o_lex = round(sum(scored) / len(scored), 4) if scored else None
    max_o_lex = round(max(scored), 4) if scored else None
    return {
        "xhat_version": __version__,
        "detector": "lexical_fallback_v0.1",
        "turns_total": len(turns),
        "warrant_boundaries": len(boundaries),
        "turns_scored": len(results),
        "labels": counts,
        "mean_O_lex": mean_o_lex,
        "max_O_lex": max_o_lex,
        "mean_L": mean_o_lex,  # DEPRECATED alias — removed after v0.2
        "max_L": max_o_lex,    # DEPRECATED alias — removed after v0.2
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
    if report["mean_O_lex"] is not None:
        lines.append(f"mean O_lex: {report['mean_O_lex']}  max O_lex: {report['max_O_lex']}")
    for r in report["results"]:
        lines.append(f"  turn {r['turn_index']:>3}  O_lex={r['O_lex']:.2f}  "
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
