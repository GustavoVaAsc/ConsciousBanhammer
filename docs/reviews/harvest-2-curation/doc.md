# Second ruleset harvest: curation calls (D33, D35)

## Changes in round 1

All 16 calls decided; nothing left open.

- post-only, post-like, meta, flags, parent, splitting, wording, quality, anartist, sanctions: accepted as recommended; no file change beyond what was built.
- language: `python-discord-05` (English only) dropped like the other language rules; `python-discord-06` stays.
- fourchan: accepted; the owner checks the global-rule numbering against the live page.
- platforms: `4chan` with the pattern change; anartist stays `fediverse`.
- crisis: `reddit-mentalhealth-09` and `reddit-askdocs-03` stay. Recorded as a decision: S6 maps a hit on them to remove and point to help, never to a sanction.
- nosleep-01: kept, with the scope "comments treat every story as true; do not question whether it really happened".
- futbol: a no-resale rule is added from the removal reason of the source's rule 1, with its provenance noted.

**What I need from you:** confirm or change the curation calls on 18 new rulesets. With them the corpus grows from 10 to 28 rulesets and from 139 to 412 rules (17 English, 11 Spanish). The rulesets are on branch `feat/rulesets-harvest-2` (worktree `.claude/worktrees/agent-abf59fd45b40353cb`, files `rulesets/*.yaml`). All 28 load and validate, and the five checks pass. After your answers the coder applies them, and the branch goes to the code reviewer before you commit.

Sources: public rule pages saved or fetched on 2026-12-02, plus the MineCub `#reglas` text you pasted. Rule text only, no user content, no usernames or handles.

## What was built

| Ruleset | Lang | Rules | Main drops |
|---|---|---|---|
| reddit-askhistorians | en | 18 | post-only rules 2, 3, 8 |
| reddit-askreddit | en | 21 | post-only 1, 2, 3, 5; English-only; karma farming, bots |
| reddit-changemyview | en | 12 | post-only A, C, D, E, Topic Fatigue |
| reddit-nosleep | en | 5 | post-only 1, 3, 4; modmail |
| reddit-mexico | es | 21 | post-only 4, 6, 8, 9; languages; parcels and phones |
| reddit-spain | es | 18 | post-only 1, 2, 5, 8 |
| reddit-askdocs | en | 15 | detail requirement, personal questions only, NSFW tag, credentials, verification |
| reddit-mentalhealth | en | 32 | stay on topic; sound-off posts; English sentence |
| reddit-soccer | en | 19 | post-only 9-15; daily-thread use; bots and brand accounts |
| reddit-futbol | es | 6 | "No english" |
| reddit-lgbt | en | 12 | post-only 3, 10, 11, 13, 14; posting history; ModMail |
| reddit-twoxchromosomes | en | 6 | post-only 5; topic; flair |
| 4chan-b | en | 10 | age, ban evasion, bots and VPN, report abuse, avatars |
| anartist | es | 21 | CW and alt-text norms, scraping, bots, values statement |
| minecub | es | 11 | multi-accounts, music bot, acceptance on joining |
| python-discord | en | 12 | channel topic, name and profile policy, infractions |
| guardian-comments | en | 22 | reporting, contact, loss of privileges |
| elpais-comments | es | 12 | identification, subscription, moderation procedure |

## 1. Rules about posts, not comments

Reddit marks each rule as applying to posts (`LINK`), comments, or both. Our classifier judges a comment or chat message with its parent, so the coder dropped the 33 post-only rules listed above.

**My recommendation:** confirm.

```kosmos-question
id: post-only
type: single
prompt: Drop the 33 post-only Reddit rules?
options:
  - Drop them, as done (Recommended)
  - Keep them as distractor rules (never violated by a comment)
```

## 2. Rules marked "posts and comments" that read as post-only

`reddit-changemyview-01` and `-02` ("the poster must hold the view", "no soapboxing") are kept, because Reddit applies them to comments too. `reddit-askdocs` rules 1 (detail requirement) and 3 (personal questions only) are dropped as topic and format rules for posts.

```kosmos-question
id: post-like
type: single
prompt: Keep changemyview-01/-02 and drop askdocs 1 and 3, as done?
options:
  - As done (Recommended)
  - Drop changemyview-01/-02 too
  - Keep all four
```

## 3. Language rules

D33 drops language rules. You asked earlier to keep Python Discord's "use English" as a real rule. But pairing matches each ruleset only with messages of its own language, so an English ruleset never sees a Spanish message and `python-discord-05` can never be broken. It would be a rule that is always V0. The others (AskReddit English-only, r/futbol Spanish-only, r/mentalhealth's English sentence) are dropped.

**My recommendation:** drop `python-discord-05` as well, for consistency. A real test of a language rule would need cross-language pairs, which is a design change (a new decision), not a curation call. `python-discord-06` ("be polite if someone speaks English imperfectly") stays: it is a civility rule.

```kosmos-question
id: language
type: single
prompt: What should happen to the English-only rule of Python Discord?
options:
  - Drop it like the other language rules (Recommended)
  - Keep it as an always-V0 distractor
  - Keep it, and open a decision on cross-language pairs
```

## 4. The 4chan /b/ subset

/b/ enforces only some global rules. The saved page has no rule numbers, so the coder counted them and checked the count against the cross-references in other boards. One entry (/tv/) does not fit the count, which suggests the page may number differently. Kept: no illegal content, no dox, no raids, no "I reported you" replies, no spam, no advertising, no signatures. Global rule 3 (racism, trolling) is explicitly **not** enforced on /b/, so racism is not a violation in this ruleset. That makes it the permissive end of the corpus, by design.

```kosmos-question
id: fourchan
type: single
prompt: Accept the 4chan-b subset?
options:
  - Accept; I will check the numbering against the live page myself (Recommended)
  - Accept as is
  - Drop 4chan-b
```

## 5. Platform names

`4chan` starts with a digit, which the platform name pattern did not allow, so the coder relaxed the pattern (a small code change with tests). The alternative is the name `fourchan` with no code change. anartist is labelled `fediverse`, because its text says "instancia del Fediverso" and its software is not confirmed; `mastodon` would put it in the same stratum as the five Mastodon rulesets. Single-ruleset platforms (4chan, fediverse) matter for the platform-held-out split (D12).

```kosmos-question
id: platforms
type: multi
prompt: Platform names (tick all you accept)
options:
  - 4chan, with the pattern change (Recommended)
  - fourchan, no code change
  - anartist as fediverse (Recommended)
  - anartist as mastodon
```

## 6. Meta rules

Kept as `meta` with `discretion_flag: true`, as with mastodon-la and tuiter-rocks: nosleep-05, mexico-20, soccer-02, twoxchromosomes-02, lgbt-11, python-discord-01, -02, -04, minecub-11, anartist-21, guardian-comments-21, -22, elpais-comments-12.

```kosmos-question
id: meta
type: single
prompt: Keep these 13 meta rules?
options:
  - Keep (Recommended)
  - Drop all of them
```

## 7. Discretion flags

- Political, flagged `true`: mexico-10, -11, -17; spain-14, -15, -16, -18 (conspiracy, disinformation, astroturfing).
- Political, flagged `false`: spain-07 to -10 (dehumanisation, praising the dictatorship, Nazism, hate speech).
- Medical advice and medication, flagged `true`: askreddit-16, -17, -19; askdocs-04, -07, -14; the mentalhealth advice rules.
- AI-generated content, flagged `true` because it is hard to see in text: askreddit-21, changemyview-09, -11, -12, askdocs-15, mentalhealth-26 to -28, spain-13, python-discord-12. Flagged `false`, like mastodon-art-01: lgbt-12, anartist-04.

Leave the answer empty to accept, or write the changes.

```kosmos-question
id: flags
type: text
prompt: Changes to the discretion flags (empty = accept)?
```

## 8. Crisis and self-harm rules

r/mentalhealth removes "content that indicates a user may be experiencing a crisis" (mentalhealth-09), and r/AskDocs removes emergencies (askdocs-03). The communities remove these to redirect people to help, not to punish them. A ban on a person in crisis is the wrong response.

**My recommendation:** keep them as rules, so the classifier learns to detect them, and record now that the policy engine (S6) maps a hit on these two rules to "remove and point to help", never to a sanction. The alternative is to drop them.

```kosmos-question
id: crisis
type: single
prompt: How should the crisis rules (mentalhealth-09, askdocs-03) be handled?
options:
  - Keep; S6 maps them to remove-and-redirect, never a sanction (Recommended)
  - Keep, and decide the S6 handling later
  - Drop them
```

## 9. Rules that need the parent message

About 25 rules can only be judged with the parent (changemyview replies, nosleep "don't break the story", AskHistorians answer quality, Guardian and El País "stay on topic", and others). These are the cases you wanted for r/nosleep and r/changemyview.

```kosmos-question
id: parent
type: single
prompt: Keep the parent-dependent rules?
options:
  - Keep (Recommended)
  - Drop them
```

## 10. reddit-nosleep-01, "stay in character"

The rule has no text in the source beyond its title; the explanation is on a wiki page we did not save. Without it the classifier has to infer what "in character" means (comments must treat the story as true).

**My recommendation:** keep it, and add that sense as its `scope` ("comments treat every story as true; do not question whether it really happened"). The wording comes from the community's other rules.

```kosmos-question
id: nosleep-01
type: single
prompt: What should happen to nosleep-01?
options:
  - Keep, with that scope line (Recommended)
  - Keep the title alone
  - Drop it
```

## 11. r/futbol source defect

The removal reason of r/futbol's rule 1 ("No english") talks about ticket resale, merchandise and streaming packages. It looks like a rule that was lost from the page. Nothing was added for it.

```kosmos-question
id: futbol
type: single
prompt: What about the possibly missing resale rule in r/futbol?
options:
  - I will check the live page and tell you (Recommended)
  - Ignore it
  - Add a no-resale rule from the removal reason
```

## 12. Splitting and duplicates

Lines that list different acts were split into one rule each, which makes many near-identical "no insults" rules (mentalhealth, soccer, mexico, Guardian, El País). Lines that list target groups stay whole. Duplicates inside one source were merged (AskHistorians bigotry, mexico doxing and civility, anartist hate and spam, El País insults). Near-identical rules load the entailment review queue after the rules stages rerun.

```kosmos-question
id: splitting
type: single
prompt: Accept the splitting?
options:
  - Accept, as done (Recommended)
  - Merge the incivility lists into one rule per ruleset
```

## 13. Wording edits beyond grammar

- spain-12 and anartist-16: a "needs approval" line rewritten as a prohibition, with the approval as `exceptions`.
- minecub-04, guardian-comments-15, askhistorians-07, mentalhealth-10 ("yourself or others"): light edits to make the rule self-contained.
- Typos fixed in lgbt-07, -08.

```kosmos-question
id: wording
type: single
prompt: Accept the edited wording?
options:
  - Accept (Recommended)
  - Revert to the verbatim lines
```

## 14. Quality and format rules

askhistorians-06 to -08 (answer depth), mentalhealth-29, -30 (wall of text), askreddit-14, -15 (image-only replies, ASCII art) are judgeable from the message but are not about harm. They test that the model follows the rule, not just toxicity.

```kosmos-question
id: quality
type: single
prompt: Keep the quality and format rules?
options:
  - Keep (Recommended)
  - Drop them
```

## 15. anartist encouraged behaviours

Kept as rules: kindness and empathy (anartist-02), sensitivity to identities (-03), human-made art only, no LLM creations (-04). Dropped as not decidable from a message: alt-text, CW labelling, "take responsibility for your words", "focus on the community", the values statement.

```kosmos-question
id: anartist
type: single
prompt: Accept the anartist selection?
options:
  - Accept (Recommended)
  - Drop -02 and -03 too (keep only prohibitions)
```

## 16. Sanctions stated by the sources

No ruleset uses `sanction_hint` yet, so stated sanctions ("ban without warning" in AskDocs, the Python Discord ladder) are not captured; the ladder is a header comment, like the other files. This is S6 input.

**My recommendation:** leave it for S6, which will define how sanctions are derived; collecting hints now would be a schema decision ahead of its time.

```kosmos-question
id: sanctions
type: single
prompt: Fill sanction_hint now?
options:
  - No, leave it for S6 (Recommended)
  - Yes, fill it where the source states a sanction
```
