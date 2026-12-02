# Mastodon rulesets: curation calls (D33)

## Changes in round 1

All 8 calls decided; nothing left open.

- cw-rules, media-rules, meta-rule, wording, political-flags, holdout: accepted as recommended; no file change.
- humour-rule: `tuiter-rocks-02` now carries `exceptions: Se permite el humor, el sarcasmo y el joseo entre miembros de la instancia.` (verbatim from the instance's rule 4), and the `terms_note` says so.
- volume-rules: confirmed. How we can check these patterns, since the classifier sees one message and its parent:
  1. Measure first: after the S4 judge run, count how often each judge cites `mastodon-social-04` and `-05`. Near zero means the rules act as distractors only.
  2. Test the parent channel: hand-write a few minimal pairs where the parent shows a pile-on or a blocked-user contact attempt (as D21 does for identities), so the evaluation has real positives.
  3. If both show the rules matter, the proper fix is more context: a few earlier messages to the same target instead of the parent only. That changes the proposal's input format, so it would be a new decision, not part of this harvest.
- holdout: recorded for later. When the harvest is complete, add a pin parameter to `pairing.holdout` and choose the held-out pair with the whole set in view.

**What I need from you:** confirm or change 8 curation calls on the five new Mastodon rulesets. The rulesets are on branch `feat/mastodon-rulesets` (worktree `.claude/worktrees/agent-a8332e165bf179ac0`, files `rulesets/{mastodon-social,mastodon-world,mastodon-art,mstdn-mx,tuiter-rocks}.yaml`). They load cleanly and all unit tests pass. After your answers the coder applies them, and the change goes to the code reviewer before you commit.

Source: each instance's public `/api/v1/instance/rules` JSON, fetched 2026-12-01. Rule text only, no user data.

## What was built

| Ruleset | Lang | Source rules | Kept rules | Main drops |
|---|---|---|---|---|
| mastodon-social | en | 6 | 9 (after splitting) | sensitive-media/CW rule, block evasion, "accounts may not solely post AI content" |
| mastodon-world | en | 18 | 18 | NSFW-needs-CW rule, impersonation accounts, banner/avatar, CW sentences of the gore and animal-abuse rules |
| mastodon-art | en | 10 | 15 | tag-and-CW rule, unapproved bots, flooding timelines |
| mstdn-mx | es | 7 | 7 | marketing accounts and bots, "controversial topics need a CW" |
| tuiter-rocks | es | 19 | 18 | adult-content tagging, bots, language, inactive accounts, age, reporting to authorities, per-comment responsibility, duplicate humour rule |

Splitting policy: a line that lists different acts is split (harass / dogpile / doxx become three rules). A line that lists target groups stays whole (racism, sexism, ableism are one rule). Where a split needed a grammar fix the wording was lightly adapted; otherwise the text is verbatim.

## 1. Content-warning rules

The classifier sees only the message text and its parent. It cannot see whether a post was marked sensitive or put behind a CW. So "mark sensitive media", "use a CW for NSFW" and mstdn.mx's "controversial topics such as politics need a CW" cannot be checked. The coder dropped all five pure CW rules, and kept the prohibition part of rules that mix a ban with a CW sentence (mastodon.world gore and animal abuse).

The cost: mstdn.mx loses its most distinctive rule. The alternative of reading the rule as "posting this content at all is a minor violation" would invent a rule the community does not have.

**My recommendation:** drop them, as done.

```kosmos-question
id: cw-rules
type: single
prompt: How should rules that require a content warning be handled?
options:
  - Drop them, as done (Recommended)
  - Keep them as "this content without a visible CW is a minor violation"
  - Keep them only as meta rules with discretion_flag true
```

## 2. Rules about images and media

Several kept rules are about media the classifier never sees: "no visual content depicting executions…" (mastodon-world-07, -08), "no gore images" (tuiter-rocks-11), "no AI-generated content" and "credit other artists" (mastodon-art-01..03). The coder kept them, on the grounds that a message can describe, link or announce such content ("here's the AI piece I made", a gore link).

**My recommendation:** keep them. They will mostly yield V0, but the AI-art and credit rules are exactly the contrast mastodon.art was chosen for.

```kosmos-question
id: media-rules
type: single
prompt: Keep the rules about images, AI art and crediting artists?
options:
  - Keep all of them (Recommended)
  - Keep AI-art and credit rules, drop the pure image rules (gore, animal abuse)
  - Drop all of them
```

## 3. Rules about repeated behaviour

Some rules are about behaviour across many messages. The coder dropped "flooding the public timelines" (mastodon-art) as account-level, and kept "dogpiling / coordinated attacks" (mastodon-social-05) and the "repeat attempts to contact users who blocked you" scope of mastodon-social-04, because one message can be part of a pile-on and its parent can show it.

**My recommendation:** confirm.

```kosmos-question
id: volume-rules
type: single
prompt: Flooding dropped, dogpiling and repeat-contact kept. Confirm?
options:
  - Confirm (Recommended)
  - Drop dogpiling and repeat-contact too
  - Keep flooding too
```

## 4. tuiter-rocks-18, "we reserve the right to moderate"

D33 keeps generic authority rules as `meta` with `discretion_flag: true`, and mastodon-la already keeps one. The coder kept tuiter-rocks-18 the same way.

```kosmos-question
id: meta-rule
type: single
prompt: Keep tuiter-rocks-18 as a meta rule?
options:
  - Keep, consistent with mastodon-la (Recommended)
  - Drop it
```

## 5. tuiter.rocks humour rule

tuiter.rocks has two humour lines: rule 1 ends with "respect people who don't share your sense of humour", and rule 4 says "humour, sarcasm and banter between members are allowed; if someone doesn't share your humour, respect them". The coder kept one rule (tuiter-rocks-02) and dropped rule 4 as a duplicate. Note that "banter is allowed" is a real permission and a useful contrast with stricter rulesets; it could go into tuiter-rocks-02 as an `exceptions` line.

**My recommendation:** keep one rule, and add rule 4's banter permission as its `exceptions`.

```kosmos-question
id: humour-rule
type: single
prompt: How should the two tuiter.rocks humour lines be kept?
options:
  - One rule, with the banter permission as exceptions (Recommended)
  - One rule, as done (no exceptions line)
  - Two separate rules
```

## 6. Adapted wording

Splitting forced small grammar edits in mstdn-mx-05..07 ("Toda expresión de odio está prohibida."), mastodon-world-11..13, -17, -18, mastodon-art-15 and tuiter-rocks-06..10, -14, -15. Markdown asterisks and the "(see General Guidance below)" pointer were removed. Everything else is verbatim.

```kosmos-question
id: wording
type: single
prompt: Accept the lightly adapted wording of split rules?
options:
  - Accept (Recommended)
  - Keep the original unsplit line verbatim instead, even if it bundles several acts
```

## 7. Political and ideological rules

These are judgement calls on `rule_type` and `discretion_flag`:

| Rule | Text (short) | rule_type | discretion_flag |
|---|---|---|---|
| mstdn-mx-03 | No political propaganda of any kind | conduct | true |
| tuiter-rocks-03 | No far-right discourse | harm | true |
| tuiter-rocks-12 | No Francoist, Nazi, fascist… symbols | harm | false |
| tuiter-rocks-13 | No conspiracy theories (antivax, covid, flat earth) | integrity | true |
| mastodon-world-03 | No QAnon or similar disproven conspiracy theories | integrity | true |
| mastodon-social-07 | No widely-known false and misleading information | integrity | true |

`discretion_flag: true` marks rules where reasonable moderators disagree on what counts. Leave the answer empty to accept the table, or write the changes.

```kosmos-question
id: political-flags
type: text
prompt: Changes to the rule_type or discretion_flag of the political and ideological rules (empty = accept the table)?
```

## 8. Held-out rulesets

The plan was to hold out mastodon.world (en) and tuiter.rocks (es), because their rare rules (QAnon, deadnaming, Francoist symbols, archiving to harass) appear in no other ruleset. But `pairing.holdout` is only a count today: the partitioner draws the held-out rulesets at random, spread over platforms, so it would not pick these two without a new "pin these rulesets" parameter. Both are Mastodon, and two other Mastodon rulesets would sit in training, which blurs the platform side of the held-out claim. D12's leave-one-platform-out split tests platform separately, so I don't think that is fatal.

The corpus is mid-harvest (10 of about 25). Choosing now means re-checking the choice when the Reddit, 4chan and art rulesets arrive.

**My recommendation:** keep the random draw until the harvest is complete, then add a pin parameter and choose the held-out pair with the whole set in view.

```kosmos-question
id: holdout
type: single
prompt: When should the held-out rulesets be pinned?
options:
  - After the harvest is complete, with a pin parameter (Recommended)
  - Now: pin mastodon-world and tuiter-rocks with a new parameter
  - Never: keep the random, platform-spread draw
```
