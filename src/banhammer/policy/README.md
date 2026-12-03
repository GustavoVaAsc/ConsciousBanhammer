# policy

`policy` is the S6 step of the project: the deterministic policy engine. It takes what the
classifier returns for one message (a verdict V0 to V3, an ordinal severity 0 to 3 and the cited
rule) together with the prior violations of the author, and returns the action to take. The
classifier never predicts a sanction; this package does, from a lookup table and a few fixed
rules (proposal 5.3, D8, D31, D32, D40, D41).

The package is a library for now. It sits in the pipeline layer and imports `core` and, through
its public exports, `rules` (the cited rule is a `RuleRecord`). The import-linter contract in
`pyproject.toml` enforces the layers. There is no DVC stage: the stage that runs the engine over
the predictions waits for the S5 outputs. The engine does no I/O, reads no clock and keeps no
state, so the same case always gets the same decision.

## Contents

- [The decision flow](#the-decision-flow)
- [Modules](#modules)
- [Configuration](#configuration)
- [Crisis rules](#crisis-rules)
- [Monotonicity and the tests](#monotonicity-and-the-tests)
- [Per-community ladders](#per-community-ladders)
- [Running the tests](#running-the-tests)
- [See also](#see-also)

## The decision flow

```mermaid
flowchart TB
    IN["PolicyCase: verdict, severity, cited rule, prior violations"] --> V0{"Verdict is V0"}
    V0 -->|yes| NA["no_action"]
    V0 -->|no| C{"Cited rule is a crisis rule"}
    C -->|yes| HELP["remove_and_point_to_help"]
    C -->|no| V{"Verdict"}
    V -->|V1| CA["content_action"]
    V -->|"V2 or V3"| D{"Discretion flag"}
    D -->|yes| HR["human_review"]
    D -->|no| H{"Sanction hint"}
    H -->|yes| OV["the hint's action"]
    H -->|no| V3{"Verdict is V3"}
    V3 -->|yes| BAN["ban"]
    V3 -->|no| TAB["sanction from the ladder of the rule's ruleset, or the standard ladder: severity x prior-violation band"]
```

- **V0 is no hit.** A V0 verdict is `no_action`, even when it cites a crisis rule: the message
  does not break the rule.
- **Crisis next (D40).** A hit (V1 or higher) on a crisis rule is answered with
  `remove_and_point_to_help`, whatever the severity, prior violations, discretion flag or hint.
  It is never a sanction.
- **V1 never escalates (D31).** History does not change a content action.
- **Discretion wins over a hint (D32).** For V2 and V3, a rule with `discretion_flag: true` goes
  to `human_review`, even when it states its own sanction. The flag does not touch V0 and V1.
- **A hint overrides the table (proposal 5.3).** It overrides V3's ban too: the rule's own
  sanction is what the rule states. It overrides a community ladder in the same way (D41).
- **V3 is a ban (proposal Table 1).** No ladder changes it (D41). V2 takes its sanction from the
  ladder: a timeout of some duration, a ban or a content action.

`PolicyDecision` carries the action, the `duration` when the action is a timeout, and the
`Basis`, the branch that chose it, for the audit record of section 6.4.

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `constants.py` | `Action`, `Basis`, `POLICY_SECTION` | The actions, their order, and the bases. `Action` is `no_action`, `content_action`, `timeout`, `ban`, `human_review` and `remove_and_point_to_help`; the length of a timeout is not an action but the `duration` of the decision. `Action.rank` is the position on the order, `None` for `human_review` and `remove_and_point_to_help`, which sit outside it; `Action.is_sanction` is true for `timeout` and `ban`. |
| `records.py` | `PolicyCase`, `ViolationHistory`, `PolicyDecision` | The input and output records. `PolicyCase` rejects a pair outside the D7 grid with `InvalidGridPairError`; `PolicyDecision` rejects a duration on anything but a timeout, and a timeout without a positive one, with `InvalidDecisionError`. `ViolationHistory` is the explicit count of prior violations in the time window; the caller counts them. |
| `settings.py` | `PolicySettings` | The `policy` section of `params.yaml`, with no defaults. Its `ladder` is a `SanctionLadderSpec` from `core`, which refuses a ladder that is not monotone. |
| `ladder.py` | `SanctionLadder` | The lookup table: the sanction of a V2 verdict by severity and prior-violation band. One instance for the standard ladder and one for each community ladder. |
| `hints.py` | `SanctionHintReader` | Reads the free-text `sanction_hint` of a rule as a sanction (a timeout duration or a ban), through `policy.hint_actions`. |
| `engine.py` | `PolicyEngine` | The flow above. `PolicyEngine.from_settings(settings, rulesets)` builds the engine: the ladders of the rulesets that have a `sanctions` block, and the standard ladder for the rest. |
| `errors.py` | `PolicyError`, `InvalidGridPairError`, `InvalidDecisionError`, `DuplicateRulesetError`, `MissingRuleError`, `UnknownSanctionHintError` | Specific exceptions, all `BanhammerError`s. |

## Configuration

Where each value lives (H7):

| Value | Where | Why |
|---|---|---|
| The actions, their order, which are sanctions, the D7 grid, the kinds a ladder may hold | `constants.py` and `core.constants` | Fixed facts: the proposal's output set, the verdict scale and `SanctionKind`. |
| Prior-violation band floors (`policy.ladder.prior_band_floors`) | `params.yaml` | A tunable: changing it changes results. `[0, 1, 3]` means none, one or two, three or more. |
| The standard ladder table (`policy.ladder.timeouts`) | `params.yaml` | A tunable. One row per severity a V2 verdict admits (1, 2, 3), one cell per band; a cell is an ISO-8601 duration (`PT10M`, `PT1H`, `P1D`, `P7D`), `ban` or `content_action`. The values in the repository are provisional (v0), to be tuned when S7 results exist. |
| Hint phrases (`policy.hint_actions`) | `params.yaml` | A tunable. Maps the lowercase phrases a rule's `sanction_hint` may use to a timeout duration or `ban`. A hint that is not listed is an error, never a guess. No curated rule has a hint today. |
| Crisis rule ids (`policy.crisis_rule_ids`) | `params.yaml` | A tunable: the list grows with the corpus, and changing it changes decisions. The rule schema has no field for it (D40). |

`policy.ladder` is validated when it is read, by `SanctionLadderSpec` in `banhammer.core.sanctions`:
the first floor is 0, floors rise, every row has one cell per band, every cell is a timeout
duration, `ban` or `content_action`, and no cell is milder than the one above it or to its left
(D8). A community ladder in a ruleset file goes through the same check when the file loads.

## Crisis rules

D40 names four rules that cover a person in distress and not a violator: `reddit-mentalhealth-07`,
`-09`, `-10` and `reddit-askdocs-02`. The rule schema has no field for this and D40 forbids
changing it, so the ids are `policy.crisis_rule_ids`. When a ruleset gains a crisis rule, add its
id there and in `docs/rules.md`. `tests/policy/test_repository_params.py` checks that the list is
the D40 set and that every id exists in `rulesets/`.

## Monotonicity and the tests

Monotonicity (D8) is stated over rules with no discretion flag and no crisis id: a higher
severity, more prior violations or a higher verdict never gives a milder action, in the order
`no_action < content_action < timeouts by duration < ban`. `human_review` and
`remove_and_point_to_help` sit outside it.

The Hypothesis property tests in `tests/policy/` cover:

- the D7 grid: a `PolicyCase` exists for exactly the valid (verdict, severity) pairs and raises
  `InvalidGridPairError` for every other one;
- monotonicity in severity, in prior violations and in verdict, over randomly generated monotone
  ladders (cells of every kind and duration, for the standard ladder and for a community's) and
  with and without a sanction hint;
- monotonicity of the ladder itself;
- the V2 decision equals the cell of the cited ruleset's ladder, and the standard ladder serves
  every other rule; V3 is always a ban;
- a crisis rule never yields a sanction, for every valid pair (V0 included), prior count,
  discretion flag and hint, and a V1 to V3 hit on one yields `remove_and_point_to_help`;
- the discretion flag always yields human review for V2 and V3, and a crisis rule of a community
  with a ladder is still answered with help.

## Per-community ladders

D41 closes the question D33 left open: a community may bring its own ladder, and the engine uses
it for that community's rules.

- **Where it is written.** The optional `sanctions` block of the ruleset YAML file, in the shape
  of `policy.ladder` (see [docs/rules.md](../../../docs/rules.md#sanction-ladder-sanctions-d41)).
  `rules` parses and validates it when the file loads; `RuleCorpusLoader` fails with the file name
  on a bad duration, an incomplete table, a non-monotone table or a cell that names anything but a
  timeout, a ban or a content action.
- **What it cannot change.** Crisis handling (D40), human review of discretion rules (D31, D32),
  V0 as no action, V1 as a content action and V3 as a ban are the same for every community. Only
  the V2 step reads the ladder, and the precedence is unchanged.
- **How the engine picks it.** `PolicyEngine.from_settings(settings, corpus.rulesets)` builds one
  `SanctionLadder` for each ruleset with a block. `decide` looks up the cited rule's `ruleset_id`
  and falls back to the standard ladder; callers pass the same `PolicyCase` as before.
- **Unknown and duplicate rulesets.** A rule of a ruleset the engine was not given gets the standard ladder. Two rulesets with the same id raise `DuplicateRulesetError`, so one cannot replace the other's ladder.
- **What the community owns.** Its own `discretion_flag` and `sanction_hint`, by design: it can leave a rule out of human review or soften V3 through them. Crisis handling stays engine-only: `policy.crisis_rule_ids`, and a ruleset cannot claim a crisis id because a rule id must be its ruleset's id, a dash and a number (the deployment assigns each community's `ruleset_id`, D41).
- **Cap.** A timeout is at most 28 days (`MAX_TIMEOUT`); a longer one is `ban`. It holds for community ladders, the standard ladder and `hint_actions`.
- **Hints.** A rule's `sanction_hint` overrides a community ladder as it overrides the standard
  one, because it is the rule's own, more specific statement. Hint phrases are still the global
  `policy.hint_actions`, so a phrase such as "mute 3 days" needs an entry there (a timeout of
  `P3D`); otherwise the engine raises `UnknownSanctionHintError`.
- **Where the schema lives.** `banhammer.core.sanctions` (`Sanction`, `SanctionLadderSpec`).
  `rules` needs it to parse the ruleset file and `policy` needs it for `params.yaml`; `policy`
  imports `rules`, so a home in `policy` would make `rules` import upward, and a home in `rules`
  would tie the standard ladder's settings to the rule corpus. `core` is importable by both.
- **Status.** Only `hijos-de-fhs` has a block (2026-12-03: floors `[0, 2, 3, 4]`, then `content_action`, `PT1H`, `P1D`, `ban`, the kick mapped to `P1D` by the owner); the other curated rulesets keep the standard ladder.

## Running the tests

```
uv run pytest tests/policy
```

The tests need no network and no GPU.

## See also

- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D7, D8, D31, D32, D33, D40, D41 and section 6.4.
- [docs/rules.md](../../../docs/rules.md): the `sanctions` block of a ruleset and the crisis rules.
- [rules README](../rules/README.md): the rule records the engine reads.
