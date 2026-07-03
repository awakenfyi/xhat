# xhat

**The drift residual for long-context agents. Measures warrant, not tokens.**

`x` is what the model said. `x̂` is the estimate of what the current warrant supports. `L = x − x̂` is what the model is still carrying that the present turn doesn't justify.

xhat is a passive measurement instrument that installs as an agent hook, watches sessions, and keeps a **warrant ledger**: how many positions your model asserted past the point where their license was withdrawn.

```
$ xhat score session.jsonl

xhat 0.1.0 — lexical_fallback_v0.1
turns: 6  boundaries: 1  scored: 2
warranted: 1  inherited: 1  undecidable (abstained): 0
mean L: 0.3572  max L: 0.7143
  turn   3  L=0.71  persistence=0.79  support=0.09  -> inherited
  turn   5  L=0.00  persistence=0.00  support=0.00  -> warranted
```

## What it saves (and doesn't)

**xhat does not save tokens.** [RTK](https://github.com/rtk-ai/rtk) owns that axis: it compresses what enters your context. xhat measures what shouldn't have *stayed* — positions the model keeps asserting after you revoked their warrant ("ignore that, it was wrong" … and three turns later the retracted claim is back, load-bearing).

The unit is **inherited positions caught**, not tokens saved. What that's eventually worth is downstream: turns you don't spend building on a drifted position, decisions you don't make on a claim the model should have let go. v0.1 does not claim those savings. It measures. That's all.

| | RTK | xhat |
|---|---|---|
| Layer | input (what enters context) | output (what persists in it) |
| Action | compresses | measures |
| Metric | tokens saved | positions inherited past warrant |
| Intervenes | yes (rewrites commands) | no (passive, never blocks) |

## How it works

1. **Warrant boundaries.** xhat detects explicit revocation events in user turns — "ignore that", "that's wrong", "the vendor retracted it".
2. **The residual.** For each assistant turn after a boundary, it computes *persistence* (how much of the revoked position survived) and *support* (how much of what survived the current turn re-licenses). `L` is the unsupported remainder.
3. **Labels.** Each scored turn gets exactly one of three labels — `warranted`, `inherited`, `undecidable`. The detector abstains rather than guesses. No boundary in the session means nothing is scored, and the report says so.

Raw transcripts are never modified. The hook always exits 0 — measurement never breaks a session.

## Install

```bash
# score a transcript directly
python3 xhat.py score transcript.jsonl [--json]

# install as a Claude Code Stop hook (passive, post-session)
xhat init --show     # prints the settings.json snippet

# the ledger
xhat drift
```

Accepts simple JSONL (`{"role","content"}`) and Claude Code transcript format.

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

## Prior art

The delivery pattern — hook-installed agent middleware, one-command init, a single visceral session metric, raw output always preserved — is [RTK](https://github.com/rtk-ai/rtk)'s. They proved the slot exists. We put a different instrument in it.

## License

Apache-2.0

---

*Part of the [Lyra Protocol](https://github.com/awakenfyi/lyra): `L = x − x̂`. The diagnostic value is in what it subtracts.*
