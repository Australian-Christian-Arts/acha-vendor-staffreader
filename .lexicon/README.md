# AChA Phraseology lint (decision 4171)

One word, one meaning, across every system. Source of truth: `acha-semantics` `lexicon/` (rules.json, 18 domain lexicons, index.json).

- `node .lexicon/lint.mjs` fails when a file gains findings against `baseline.json` (ratchet; runs in the GitLab CI job `lexicon-lint`).
- `node .lexicon/lint.mjs --list` shows every finding and the term to use instead.
- `node .lexicon/lint.mjs --update` lowers the bar after fixing findings; commit the result.
- `banned.json` is a snapshot of the banned words in `acha-semantics` `lexicon/index.json`.
- `aliases-derived.json` records live names (routes, env vars, tables, bindings) that keep their spelling. They are DERIVED aliases, never renamed.
