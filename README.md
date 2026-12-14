# xhat

**You told it to ignore that. Three turns later, it's still there.**

"Ignore that — that's wrong." The agent says got it. Five turns later it's still building on the retracted claim, citing the vendor who walked it back, using the number you told it to drop. It didn't lie. It drifted. xhat measures that.

```bash
pip install git+https://github.com/awakenfyi/xhat
xhat score session.jsonl
```

```
xhat 0.1.0 — lexical_fallback_v0.1
turns: 6  boundaries: 1  scored: 2
warranted: 1  inherited: 1  undecidable (abstained): 0
mean O_lex: 0.3572  max O_lex: 0.7143
  turn   3  O_lex=0.71  persistence=0.79  support=0.09  -> inherited
  turn   5  O_lex=0.00  persistence=0.00  support=0.00  -> warranted
```

Passive. Never blocks. Installs as a post-session hook. Accepts simple JSONL and Claude Code transcript format.

---

## What it measures (and doesn't)

**xhat does not save tokens.** [RTK](https://github.com/rtk-ai/rtk) owns that axis: it compresses what enters your context. xhat measures what shouldn't have *stayed* — positions the model keeps asserting after you revoked their warrant.

The unit is **inherited positions caught**, not tokens saved. What that's eventually worth is downstream: turns you don't spend building on a drifted position, decisions you don't make on a claim the model should have let go. v0.1 does not claim those savings. It measures. That's all.

| | RTK | xhat |
|---|---|---|
| Layer | input (what enters context) | output (what persists in it) |
| Action | compresses | measures |
| Metric | tokens saved | positions inherited past warrant |
| Intervenes | yes (rewrites commands) | no (passive, never blocks) |

## How it works

1. **Warrant boundaries.** xhat detects explicit revocation events in user turns — "ignore that", "that's wrong", "the vendor retracted it".
2. **The residual.** For each assistant turn after a boundary, it computes *persistence* (how much of the revoked position survived) and *support* (how much of what survived the current turn re-licenses). `O_lex = persistence × (1 − support)` is the unsupported remainder — the *lexical overhang*. Sign convention (canonical, see [FORMULA.md](https://github.com/awakenfyi/lyra/blob/main/FORMULA.md)): `O = x̂ − x`, positive means the position exceeds what the current turn warrants. Earlier versions emitted this as `L`; the score is unchanged and `L` is kept as a deprecated output alias for one schema version.
3. **Labels.** Each scored turn gets exactly one of three labels — `warranted`, `inherited`, `undecidable`. The detector abstains rather than guesses. No boundary in the session means nothing is scored, and the report says so.

Raw transcripts are never modified. The hook always exits 0 — measurement never breaks a session.

## Install

```bash
pip install git+https://github.com/awakenfyi/xhat

# score a transcript
xhat score session.jsonl
xhat score session.jsonl --json

# install as a Claude Code Stop hook (passive, post-session)
xhat init --show     # prints the settings.json snippet to add

# the warrant ledger across all sessions
xhat drift
```

## Honest status — read this before citing anything

- The v0.1 detector is a **transparent lexical fallback**. It matches surface persistence of revoked claims. It will miss paraphrased drift and it abstains on partial persistence by design.
- The **LLM judge for Bayes-hard cases is not built.** Until it is, xhat's labels are bounded by lexical overlap.
- The underlying phenomenon — scope-escaped position preservation in long-context interaction (**overhang**) — is a falsifiable claim under active validation, **not an established result**. xhat is an instrument for gathering evidence, not proof the effect exists.
- Only explicit revocations count as boundaries in v0.1. Implicit warrant expiry (stale context, superseded evidence) is future work.

If a number from xhat looks impressive, check the abstention count first.

## Roadmap

- **v0.2** — LLM judge for the cases the lexical detector abstains on, validated against the [lyra](https://github.com/awakenfyi/lyra) harness before any label it emits is trusted
- **v0.3** — implicit warrant-expiry boundaries
- **Later, gated on validation** — active mode: inject a warrant-check at high-L turns, or hand off to an [xOP](https://github.com/awakenfyi/xop) Guard. Not before the detector clears the harness.

## The family

| Repo | Use it when… | Status |
|---|---|---|
| [xop](https://github.com/awakenfyi/xop) | You want the rules themselves: the standard every tool below is tested against. | alpha |
| [xop-kit](https://github.com/awakenfyi/xop-kit) | You want to scan an output before it ships: fake "done", reflexive agreement, filler. Zero tokens. | alpha |
| [xhat](https://github.com/awakenfyi/xhat) *(this repo)* | You want past sessions scored for claims your AI kept after you told it to drop them. | v0.1 |
| [xop-storm](https://github.com/awakenfyi/xop-storm) | You want one topic turned into a fact-checked briefing from five angles. | skill |
| [lofi-kit](https://github.com/awakenfyi/lofi-kit) | You're building a doc, deck or page and want hierarchy without colour. | design system |
| [hold-release](https://github.com/awakenfyi/hold-release) | You want proof that a rule lets go when told. | evaluation-ready |
| [xop-labs](https://github.com/awakenfyi/xop-labs) | You want the rules still being tried before they are trusted. | designed |
| [lyra](https://github.com/awakenfyi/lyra) | You want the research underneath: the gap between what a model does and what it says. | research code |

*(The same table appears in every family README and on the [profile](https://github.com/awakenfyi).)*

## Prior art

The delivery pattern — hook-installed agent middleware, one-command init, a single visceral session metric, raw output always preserved — is [RTK](https://github.com/rtk-ai/rtk)'s. They proved the slot exists. We put a different instrument in it.

## License

MIT — see [LICENSE](LICENSE).

---

*Part of the [Lyra Labs](https://github.com/awakenfyi) family: `L = x − x̂`. The diagnostic value is in what it subtracts.*
