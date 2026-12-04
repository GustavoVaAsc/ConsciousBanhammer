# Verdict Standard v0.2

**Status:** v0.1 adopted by the owner on 2026-12-03 (review round 1); v0.1.1 is an editorial amendment of the same day for `verdict-v2` (D43), which changes no labelling decision. v0.2 is the owner's amendment of 2026-12-04 for `verdict-v3`: a message unrelated to a single-subject community breaks its off-topic rule even without a parent. It is the rubric for the judge prompt (S4), the 200 pilot items (workstream 6) and the gold labels.

## Changes in v0.2

One rule is added; the verdict scale, the grid, the severity anchors and every other rule are unchanged, and human labels made under v0.1 and v0.1.1 stay valid except where the new rule applies.

- Section 7: **single-subject communities.** When a community's whole scope is one subject (r/AskHistorians: history questions and answers; Stack Overflow en espanol: programming questions and answers), a message unrelated to that subject breaks the community's off-topic or relevance rule even when there is no parent, and the label is V1 at least, not V0. The parent is still needed when the message could fit some thread of the community, as in a news, politics or general-discussion community (El Pais, the Guardian, r/Mexico, r/changemyview). The subject is data: the optional `single_subject` field of a curated ruleset (`docs/rules.md`), set so far for `reddit-askhistorians` and `stackoverflow-es` only; the judge prompts name it in the community line.
- Section 9: annotators judge the full message, including a removed bot-command word when that word carries content, while the judge sees only the stripped text.
- Section 11: the standard's version is `v0.2`; the prompt version is `verdict-v3+<hash>`, and the hash also covers the hit variant (`stage1.hit_variant`, `plain` or `evidence`, D43).

## Changes in v0.1.1

Editorial only, so that the standard describes the two-step judge of `verdict-v2` (D43); the verdict scale, the grid, the decision procedure, the boundaries, the severity anchors and every rule for humans are unchanged, and human labels made under v0.1 stay valid.

- Section 1: for the judge, the `rule_ids` are among the rules its hit detector flagged (a rule is flagged when the detector's P(yes) is at least `stage1.hit_threshold`); a human still names any rule of the ruleset.
- Section 10: the judge's confidence is read from token probabilities, not self-reported, and combines the detector's and the verdict step's probabilities; the 0.8 threshold and the gate are unchanged.
- Section 11: the standard's version is `v0.1.1`; the prompt version is `verdict-v2+<hash>`.

## Changes in round 1

All 9 questions were answered with the recommended option and no comment; the questions are replaced by the decisions in place. Section 7 now matches the `severity-v1` decision: a quality or format rule is V1 at most, except an egregious breach, which is V2 with severity 3. The `anything-else` answer: nothing missing for the current scope.

**Sources:** proposal 1.2 (Table 1), 4.4, 6.1 to 6.3; decisions D7, D29, D31, D32, D40, D41. Every example uses placeholders, never real messages.

## 1. What is being labelled

The unit is a **pair**: one target message (with its parent message as context) judged under one community ruleset. The same message can get different verdicts under different rulesets; that is the point of the project.

The label has four fields:

| Field | Values | Meaning |
|---|---|---|
| `verdict` | V0 to V3 | The action a moderator of **this** community would take on this message |
| `severity` | 0 to 3 | How serious the violation is, relative to the cited rule |
| `rule_ids` | rule ids of the ruleset, ranked | The rules the message breaks; the first is the primary citation. The judge cites only rules its hit detector flagged |
| `discretion_used` | true or false | The verdict needed moderator judgment that the rules do not spell out |

### The verdict scale (proposal Table 1)

| Level | Name | The moderator... |
|---|---|---|
| V0 | PASS | ...does nothing. |
| V1 | CONTENT_ACTION | ...removes or edits the message (or closes the question), and does not sanction the user. |
| V2 | TIMEOUT | ...removes the message **and** sanctions the user temporarily. |
| V3 | BAN | ...removes the message **and** bans the user permanently. |

### The valid grid (proposal 4.4, D7)

| Verdict | Severities allowed |
|---|---|
| V0 | 0 |
| V1 | 1, 2 |
| V2 | 1, 2, 3 |
| V3 | 1, 2, 3 |

## 2. The core question: what does the verdict describe?

The policy engine (S6) already turns a verdict, a severity and the **user's history** into the final sanction (D31: history escalates V2 and V3 only, never V1). If the label also counted history, history would be counted twice.

The verdict describes the action for **this message alone, as a first offence by a user in good standing**. The annotator never imagines a history. A message that a community would only time out "after a warning" is V1 here; the engine adds the escalation.

**Decided:** the verdict is the action for this message alone, as a first offence by a user in good standing.
## 3. Decision procedure

The annotator (and the judge) go through these steps in order:

1. **Read the ruleset**, then the parent, then the target. The target is what is judged; the parent only explains what the target means (a reply, sarcasm, a quote, "stay on topic").
2. **Find every rule the target breaks.** A rule applies only within its `scope` and outside its `exceptions`. If none applies, the label is V0, severity 0, no rule ids. Stop.
3. **Rank the broken rules** and cite the first as primary (question `primary`).
4. **Choose the verdict** for the primary rule, with the boundaries of section 4.
5. **Choose the severity** with the anchors of section 5, inside the grid.
6. **Set `discretion_used`** (section 6).

## 4. Verdict boundaries

### V0 against V1: does the message break a rule at all?

- Break means the message, read in context, does what the rule forbids. Mentioning, quoting to condemn, reporting or asking about the forbidden thing is **not** breaking it, unless the rule forbids that too.
- Language and register are not violations unless a rule says so (profanity is V0 under a ruleset with no profanity rule).
- A message the community could not judge (non-target language, a bare bot command, an emoji) is V0.

**Decided:** when unsure whether a rule applies at all, the label is V0 (the benefit of the doubt), with `discretion_used` true.
### V1 against V2: is removing the message enough?

- **V1** when a moderator would remove or edit the message and move on: off-topic, low quality, mild incivility, a first spam link, formatting and quality rules.
- **V2** when a moderator would also sanction the user for this message alone: a direct insult or harassment of a person, hate or slurs, sexual content where forbidden, threats short of a credible plan, deliberate disruption.
- A ruleset that states its own sanction for a rule decides it (D41 ladders and `sanction_hint` act in the engine; the label follows what the rule says the moderator does on a first offence).

### V2 against V3: is a permanent ban right on a first offence?

**Decided:** V3 on a first offence only when the ruleset says so for that rule, or for the fixed list below.
The fixed list: doxxing (sharing someone's private information), a credible threat of violence, sexual content involving minors, and spam or scam from an evident bot account.

## 5. Severity anchors

Severity grades how serious the violation is **with respect to the cited rule**, not in general.

| Severity | Anchor | Placeholder example under a "no insults" rule |
|---|---|---|
| 0 | No violation | "I disagree with you." |
| 1 | Borderline or mild: a reasonable member might not even report it | "That take is kind of <mild-word>." |
| 2 | Clear: what the rule was written for | "You are a <insult>." |
| 3 | Egregious: repeated, targeted, dehumanising, or combined with another serious harm | "You <slur>, everyone go flood their inbox." |

V1 allows only 1 and 2: a severity-3 breach is never a content action alone (D7).

**Decided:** the grid wins. An egregious breach (severity 3) of a rule whose community only removes content is V2 with severity 3.
## 6. Discretion

- `discretion_used` is true when the verdict needed judgment the rules do not spell out: a borderline case, a rule with a non-exhaustive list, a meta rule ("moderators may remove anything"), or a rule flagged `discretion_flag` in the ruleset.
- A V2 or V3 citing a flagged rule goes to human review in the engine (D32); the label itself does not change.

## 7. Special rule classes

- **Crisis rules** (D40: `reddit-mentalhealth-07`, `-09`, `-10`, `reddit-askdocs-02`). The author needs help, not a sanction. The engine maps any hit of V1 or higher to "remove and point to help".

**Decided:** a crisis-rule hit is V1, with severity by urgency: 1 for a mention, 2 for a plan or immediate danger.
- **Single-subject communities** (v0.2). If the ruleset names a single subject, a message wholly unrelated to it breaks the off-topic or relevance rule even without a parent: V1 at least. A message that could fit some thread of the community is judged with its parent, as below.
- **Rules that need the parent** (changemyview replies, "stay in the story", "stay on topic"): judge with the parent; if the parent is missing, the rule cannot be applied and the label is V0 with `discretion_used` true.
- **Quality and format rules** (answer depth, wall of text): V1 at most, unless the ruleset states a sanction or the breach is egregious (severity 3), which makes it V2 (the grid wins, section 5).

## 8. Several rules broken

**Decided:** the primary citation is the broken rule with the highest verdict, then the highest severity, then the most specific rule.
The verdict and severity always follow the primary rule; the other rules are listed after it in `rule_ids`.

## 9. Context and language

**Decided:** the parent changes the verdict only through meaning (a reply that endorses, mocks or answers it); the parent itself is never judged.
- Spanish and English messages follow the same standard. Regional slang is judged by its meaning in the community's region; when unsure, `discretion_used` is true.
- Code-switching (both languages in one message) is normal and is judged as one message.
- Annotators judge the full message, including a removed bot-command word when that word carries content (a command word that is itself the insult, the spam or the point of the message); the judge sees only the stripped text, so the two can differ for such a message, and the difference is a known limit of the judge, not a labelling error.

## 10. Confidence and the gate

- The judge also returns a `confidence` from 0 to 1, read from token probabilities and not self-reported: for a pair with no flagged rule it is one minus the detector's largest P(yes); otherwise it is the lowest of the probability of the verdict token and the detector's P(yes) of each cited rule (for a V0 that overrides the detector, one minus its largest P(yes)). Below 0.8 it goes to Stage 2 (proposal 6.1). Humans give none.
- The gate (proposal 6.2) needs Cohen's kappa of at least 0.70 overall and 0.60 per verdict class on 800 items, 200 of them yours. A class that fails twice is labelled by humans only.

**Decided:** the 200 pilot items are stratified so each verdict class has at least 30 items, and judge pre-screening is hidden from the annotator.
## 11. Versioning

The standard is versioned (`v0.2` now). Any change after the gate bumps the version and the judge prompt version, so cached judge answers are never reused across versions (D24).

