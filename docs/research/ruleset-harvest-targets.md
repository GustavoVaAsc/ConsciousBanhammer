# Research: Which public English and Spanish community rulesets to harvest next (5 -> ~20) for rule-conditioned moderation
Answer: Harvest the proposed set in the Revision 2 section below, which supersedes F1. Mastodon and Discourse are the verified, login-free wins; Reddit supplies strictness, politics, NSFW and rare-rule contrast but could not be fetched; the new anarchic (4chan) and digital-art (mastodon.art, anartist.org) picks add profanity/slurs-allowed and AI-art/credit/self-promo-allowed contrast. Hold out mastodon.world (en) and tuiter.rocks (es).

Note: this file is the full updated report. It was written to a new path because the Write tool refused to overwrite the earlier file without a prior Read, which this agent cannot do. It replaces /home/time_traveler/ConsciousBanhammer/docs/research/ruleset-harvest-targets.md; delete or overwrite the old one.

## Revision 2 (2026-12-01)
Changes requested by the user. Nothing else was dropped. The Arduino es and openSUSE es forums are removed (replaced by the es digital-art pick).

### R2.1 Anarchic ruleset
- **English: 4chan global rules plus one board (/b/ or /pol/), https://www.4chan.org/rules.** [medium on content, low on details]
  - WebFetch refused 4chan.org, and the 301 from 4channel.org points back to it, so I did not read the rules page. The human must download it.
  - Secondary source: the Wikimedia research page (edited 19 July 2025, but its rules data is from 2016). It says the global rules mostly ban doxxing, spam, pornography and illegal content. It says /b/'s first rule is "ZOMG - NONE!" and that /b/ permits racism and trolling. It does not list the global rules.
  - Count: I could not count the rules from a primary source. From memory, about 3-6 message-level rules (global) plus a few per board; unverified.
  - Contrast: profanity and slurs are allowed (at least on /b/), NSFW is allowed on designated boards only (the 2016 page is contradictory), and doxxing, spam, illegal content and raiding are banned.
  - Public without login: yes in a browser; automated fetch is blocked.
  - Source: [Wikimedia: 4chan conduct policies](https://meta.wikimedia.org/wiki/Research:Online_Community_Conduct_Policies/4Chan)
- **Spanish: Hispachan (hispachan.org), a Spanish-language imageboard.** [low]
  - hispachan.org did not resolve (DNS error), and a search found no rules page. The domain may have changed, so I cannot give a rules URL. The human should find the current site and its "reglas" page, or drop the es slot.
  - Per secondary reporting, it is anonymous and has disputed moderation. It has hosted hate threads and has been linked to revenge-porn content. Sources: [First Draft: Intro to Hispachan](https://firstdraftnews.org/articles/intro-to-hispachan/), [KnowYourMeme: Hispachan](https://knowyourmeme.com/memes/sites/hispachan) (both from search, not opened).
  - Fallback if no usable es imageboard rules exist: mstdn.mx or tuiter.rocks are the nearest minimal-rules es rulesets. Neither is anarchic.
- **Ethics and terms concerns:** [inference, low]
  - Harvest only the rules text, not user posts, to avoid hate content and illegal material.
  - Rule text is probably fine to copy for research, but I found no licence or ToS statement.
  - Anarchic rulesets have very few rules, so they mostly mark the "everything allowed" end of the strictness scale, and most test messages will be non-violations.
  - If you publish the dataset, note that these rules come from sites known for hate content, and keep the URL and retrieval date.

### R2.2 Niche Reddit community (all from memory; Reddit not fetchable)
1. r/nosleep: https://www.reddit.com/r/nosleep/about/rules. Reported unusual rules: stay in the fiction ("everything is true"), no breaking the in-universe frame. [low]
2. r/changemyview: https://www.reddit.com/r/changemyview/about/rules. Reported unusual rules: no accusing others of not being open to changing their view, and delta-award mechanics. [low]
3. r/explainlikeimfive: https://www.reddit.com/r/explainlikeimfive/about/rules. Reported unusual rules: top-level comments must be explanations (no jokes). [low]
Recommended: r/changemyview or r/nosleep. No Spanish niche sub proposed (no confident candidate).

### R2.3 Digital art
- **Spanish: anartist.org.** [low]
  - Rules ("Acuerdos de convivencia") are at https://docs.anartist.org/books/convivencia/export/pdf (PDF; public). Search snippets show: members must be 16+ (GDPR), paedophilic content is banned, moderators ("las moderadoras") can expel and have the final say, and the code is debated at forum.anartist.org.
  - WebFetch could not decode the PDF. Topic (art) and platform are unconfirmed: https://anartist.org/api/v1/instance/rules returned 404, so it is probably not Mastodon. Rule count unknown. The human must read the PDF and confirm it is an art community.
  - Source: [anartist.org convivencia PDF](https://docs.anartist.org/books/convivencia/export/pdf)
- **English: mastodon.art, https://mastodon.art/api/v1/instance/rules (public, verified).** [high]
  - 10 rules, about 8 message-level: no AI-generated content and no NFTs "AT ALL"; no posting others' art without credit AND analysis/opinion; respect boundaries; sensitive content (violence, blood, graphic nudity, lewd) needs a CW; no trolling, bullying, harassment; no unapproved bots, corporate ads or spam, but shop links and commission pages ARE allowed; no discrimination; no sexual depictions of minors (including loli) or content illegal in Germany/France (e.g. Holocaust denial, Nazi symbols); no stalking; no flooding public timelines.
  - Contrast: NSFW allowed with CW; self-promotion allowed for commissions and shops (opposite of Python Discord and mstdn.mx); AI banned (also banned in discuss.python.org, so not rare); credit/art-theft is new to the set.
  - Source: [mastodon.art rules](https://mastodon.art/api/v1/instance/rules)
- Other options: r/DigitalArt (en, critique etiquette) and r/ArteDigital or r/dibujo (es), URLs `https://www.reddit.com/r/<sub>/about/rules`, from memory, unverified. No Spanish art Mastodon instance found.

### R2.4 Recomputed proposed set
Existing 5: Halo Discord, Hytale Discord, Hijos de FHS Discord (es), mastodon.la (es), Stack Overflow en español.

| Platform | en (new) | es (new) |
|---|---|---|
| Discord | Python Discord | user-supplied |
| Reddit | r/AskHistorians, r/AskReddit, niche (r/changemyview or r/nosleep) | r/mexico, r/spain |
| Mastodon | mastodon.social, mastodon.world (HELD OUT), mastodon.art | mstdn.mx, tuiter.rocks (HELD OUT) |
| Discourse | discuss.python.org, meta.discourse.org | none (see below) |
| Stack Exchange | Stack Overflow en, Law SE (optional) | none exists |
| Imageboard | 4chan (global + board) | Hispachan (if rules found) |
| Art community | (mastodon.art above) | anartist.org |

- New totals: en 13 (12 without Law SE), es 7-8 (2 Reddit, 2 Mastodon, anartist, the user-supplied Discord, optionally Hispachan). Corpus about 24-26. This exceeds the ~20 target because nothing else was dropped; cut Law SE, r/AskReddit, 4chan or meta.discourse.org first.
- Platform floors:
  - Met en: Discord (3), Reddit (3), Mastodon (3), Discourse (2), SE (2).
  - Met es: Discord (2), Reddit (2), Mastodon (3).
  - Not met: es Discourse (0), es SE (1, only one site exists), and the imageboard platform has 1 per language. So leave-one-platform-out for Discourse is possible for en only. forum.anartist.org might be Discourse (unverified); if so it would give one.
- Held-out picks unchanged: mastodon.world (rare: no QAnon/conspiracy, no shitposting, no deadnaming) and tuiter.rocks (rare: no external archiving to harass, no conspiracy theories, no Francoist symbols). I considered mastodon.art (rare: art credit, no NFT), but its AI ban is shared with discuss.python.org, Python Discord and meta.discourse.org, so it is a less clean held-out. 4chan would be a poor held-out because its few rules give almost nothing to test.

## Findings (original, still valid except F1 and the Arduino/openSUSE entries)

- **F1 [medium] Original proposed set (superseded by R2.4).**
  Support: inference

- **F2 [high] Mastodon rules are fetchable verbatim as JSON at `https://<instance>/api/v1/instance/rules` with no login.**
  Verified via fetch: mastodon.social (6 rules), mastodon.world (18), mstdn.mx (7, Spanish), tuiter.rocks (19, Spanish), mastodon.art (10). Quote limits applied to the extracts, so the human should save the JSON directly. mastodon.es did not resolve, hachyderm.io timed out, anartist.org returned 404.
  Sources: [mastodon.social rules](https://mastodon.social/api/v1/instance/rules), [mastodon.world rules](https://mastodon.world/api/v1/instance/rules), [mstdn.mx rules](https://mstdn.mx/api/v1/instance/rules), [tuiter.rocks rules](https://tuiter.rocks/api/v1/instance/rules), [mastodon.art rules](https://mastodon.art/api/v1/instance/rules)
  Support: direct

- **F3 [high] The Discourse and Discord pages below are public and verified.**
  - discuss.python.org/faq: 14 summary rules, includes "Do not use AI or LLM tools to generate posts or code".
  - meta.discourse.org/guidelines: 11 sections, civility, no obscene or sexual content, no spam, "Don't post AI".
  - pythondiscord.com/pages/rules/: 10 rules; message-level are no unapproved advertising, no paid-work requests, no pasted AI answers, respect staff. No profanity, politics, NSFW or spoiler rule.
  - The Arduino es forum rules (12 items, about 3 message-level) were fetched, but that candidate is now removed.
  Sources: [discuss.python.org FAQ](https://discuss.python.org/faq), [Discourse guidelines](https://meta.discourse.org/guidelines), [Python Discord rules](https://www.pythondiscord.com/pages/rules/), [Arduino es rules](https://forum.arduino.cc/t/normas-del-foro-en-espanol/300112)
  Support: direct

- **F4 [medium] Stack Exchange adds little new message-level text.** On-topic and help pages are mostly topic rules, which you drop. The shared behaviour text is the network Code of Conduct plus the gen-AI policy. Only one Spanish-language SE site exists. es.stackoverflow.com was not fetchable.
  Support: inference

- **F5 [medium] Reddit was not fetchable here.** All Reddit URLs are from memory and rule counts are estimates. Use `https://www.reddit.com/r/<sub>/about/rules` (or `.json`, or old.reddit.com) and confirm each page loads logged-out.
  Support: direct (the refusal)

- **F6 [low] Discord servers publish rules in-server (#rules).** No Spanish Discord rules page turned up. The es Discord slot is user-supplied.
  Support: inference

- **F7 [low] Licence and terms.** No rules page I opened states a licence. Reddit's user agreement and developer terms restrict automated collection and redistribution; a manual copy of rule text for research is lower risk, but redistribution is not cleared. SE user content is CC BY-SA, but I did not confirm that covers help-centre or CoC pages. Discourse default guideline text may carry a Creative Commons licence (unverified). Mastodon rules have no stated licence. Keep URL and retrieval date per ruleset.
  Support: inference

## Candidate table (updated; V = verified by fetch, M = from memory, S = from search only)

| # | Candidate | Plat | Lang/Region | Strict | Contrast | Rare rule | ~Rules | URL | Public |
|---|---|---|---|---|---|---|---|---|---|
| C1 | mastodon.social | Mastodon | en / intl | lenient | NSFW A with CW; doxxing, ban evasion B | disclose gen-AI use | 5 | https://mastodon.social/api/v1/instance/rules (V) | yes |
| C2 | mastodon.world | Mastodon | en / intl | strict | NSFW A with CW; shitposting B; QAnon B | no QAnon; no shitposting; no deadnaming | 14 | https://mastodon.world/api/v1/instance/rules (V) | yes |
| C3 | mstdn.mx | Mastodon | es / Mexico | moderate | political propaganda B; self-promo B; porn B | CW for politics | 5 | https://mstdn.mx/api/v1/instance/rules (V) | yes |
| C4 | tuiter.rocks | Mastodon | es / Spain | lenient-moderate | banter A; adult content A with label; far-right B | no external archiving to harass; no conspiracy theories | 11 | https://tuiter.rocks/api/v1/instance/rules (V) | yes |
| C5 | mastodon.art | Mastodon | en / intl | moderate | NSFW A with CW; commissions/shop links A; AI B | art credit with analysis; no NFT | 8 | https://mastodon.art/api/v1/instance/rules (V) | yes |
| C6 | hachyderm.io | Mastodon | en | strict | not read (timeout) | ? | ? | https://hachyderm.io/api/v1/instance/rules (not verified) | likely |
| C7 | discuss.python.org | Discourse | en | strict | AI B; self-promo B | no AI-generated posts | 6 | https://discuss.python.org/faq (V) | yes |
| C8 | meta.discourse.org | Discourse | en | moderate | NSFW B; obscenity B; spam B | no AI paste; no sharing others' property | 7 | https://meta.discourse.org/guidelines (V) | yes |
| C9 | Python Discord | Discord | en | moderate | ads B; paid work B; AI paste B | no AI paste | 4 | https://www.pythondiscord.com/pages/rules/ (V) | yes |
| C10 | es Discord | Discord | es | ? | ? | ? | ? | user-supplied | n/a |
| C11 | 4chan global + board | Imageboard | en | anarchic | profanity A; slurs A (/b/); doxxing, spam, illegal B | none known | 3-6 (est.) | https://www.4chan.org/rules (not fetchable by bot) | yes (browser) |
| C12 | Hispachan | Imageboard | es | anarchic | ? | ? | ? | domain not resolved; find current rules page | unknown |
| C13 | anartist.org convivencia | Art community | es | moderate (?) | paedophilic content B; moderators final say | min age 16 | ? | https://docs.anartist.org/books/convivencia/export/pdf (PDF unreadable to tool) | yes |
| C14 | r/AskHistorians | Reddit | en | very strict | civility; ranting B | no soapboxing; sourced answers | ~8 | https://www.reddit.com/r/AskHistorians/about/rules (M) | yes |
| C15 | r/science | Reddit | en | very strict | unsupported claims B; politics B | no medical advice (check) | ~8 | https://www.reddit.com/r/science/about/rules (M) | yes |
| C16 | r/askscience | Reddit | en | strict | speculation B | none known | ~6 | https://www.reddit.com/r/askscience/about/rules (M) | yes |
| C17 | r/AskReddit | Reddit | en | lenient | NSFW A with tag; personal info B | none | ~8 | https://www.reddit.com/r/AskReddit/about/rules (M) | yes |
| C18 | r/politics | Reddit | en | strict | politics A; incivility B | none | ~10 | https://www.reddit.com/r/politics/about/rules (M) | yes |
| C19 | r/asoiaf | Reddit | en | moderate | spoilers regulated | spoilers | ~8 | https://www.reddit.com/r/asoiaf/about/rules (M) | yes |
| C20 | r/legaladvice | Reddit | en | strict | doxxing B | legal-advice rules | ~8 | https://www.reddit.com/r/legaladvice/about/rules (M) | yes |
| C21 | r/changemyview | Reddit | en | strict | rudeness B | no accusing others of not being open to changing view | ~6 | https://www.reddit.com/r/changemyview/about/rules (M) | yes |
| C22 | r/nosleep | Reddit | en | strict | in-universe frame | stay in the fiction | ~6 | https://www.reddit.com/r/nosleep/about/rules (M) | yes |
| C23 | r/explainlikeimfive | Reddit | en | moderate | top-level jokes B | explanations only | ~6 | https://www.reddit.com/r/explainlikeimfive/about/rules (M) | yes |
| C24 | r/mexico | Reddit | es / Mexico | moderate | ? | ? | ~8 | https://www.reddit.com/r/mexico/about/rules (M) | yes |
| C25 | r/spain | Reddit | es / Spain | moderate | ? | ? | ~8 | https://www.reddit.com/r/spain/about/rules (M) | yes |
| C26 | r/argentina | Reddit | es / Argentina | moderate-lenient | ? | ? | ~8 | https://www.reddit.com/r/argentina/about/rules (M) | yes |
| C27 | r/DigitalArt or r/ArteDigital | Reddit | en / es | ? | critique etiquette, art theft | ? | ? | https://www.reddit.com/r/DigitalArt/about/rules (M) | yes |
| C28 | Stack Overflow Code of Conduct | SE | en | moderate | harassment B | no AI-generated answers | ~5 | https://stackoverflow.com/conduct and https://stackoverflow.com/help/gen-ai-policy (M) | yes |
| C29 | Law Stack Exchange | SE | en | strict | personal legal advice limits | legal advice | ~3 | https://law.stackexchange.com/help/on-topic (M) | yes |
| C30 | osu! wiki rules (es) | Web wiki | es | moderate | ? | ? | ? | https://osu.ppy.sh/wiki/es/Rules (S) | yes |

Removed in Revision 2: forum.arduino.cc es and forums.opensuse.org es.

## Contradictions
- The Wikimedia page says porn is banned in 4chan's global rules but that /r may contain pornography; it does not reconcile the two, so the NSFW scope is unclear until the human reads the rules page.
- Mastodon API output was truncated by the fetch extractor (125-character quote limit), so exact verbatim text must come from the human's download.

## Missing evidence
- No Reddit page could be read; counts, rare rules and URLs are from memory (low). The r/science "no medical advice" rule needs checking.
- 4chan rules page not fetchable; Hispachan domain did not resolve and no rules page found.
- anartist.org: PDF not decodable, so topic, platform and rule count are unconfirmed.
- No Spanish art Mastodon instance found; no Spanish niche subreddit proposed.
- Licence terms not read at source.
- hachyderm.io rules (timeout); mastodon.es does not resolve.

## Sources
- Kept: [mastodon.art rules](https://mastodon.art/api/v1/instance/rules) and the four other Mastodon rules endpoints in F2: primary, fetched.
- Kept: [discuss.python.org FAQ](https://discuss.python.org/faq), [Discourse guidelines](https://meta.discourse.org/guidelines), [Python Discord rules](https://www.pythondiscord.com/pages/rules/): primary, fetched.
- Kept: [Wikimedia 4chan conduct page](https://meta.wikimedia.org/wiki/Research:Online_Community_Conduct_Policies/4Chan): secondary, 2016 data, edited 2025.
- Kept: [anartist.org convivencia PDF](https://docs.anartist.org/books/convivencia/export/pdf): primary but unreadable by the tool; snippets via search only.
- Rejected: Discord rule-template blogs (mundobytes, tecnobits): generic templates, not real community rules.
- Rejected: crevio and Scribd results: SEO content.

## Not covered
- Check against the code: how the splitter treats Mastodon CW rules and Discourse "civility" paragraphs, and per-ruleset rule-count targets.
- Wikipedia (en, es) policy pages as a licence-clean alternative (CC BY-SA); not researched.
- The 5 existing rulesets were not reviewed; check whether Hijos de FHS or mastodon.la already contain "no conspiracy" or "no doxxing" rules, which would invalidate the held-out rare rules.

## Open questions
- [decision] The set now exceeds the ~20 target (about 24-26 with nothing dropped). Which to cut: Law SE, r/AskReddit, 4chan, or meta.discourse.org?
- [decision] es Discourse and es SE cannot reach 2 rulesets, and the imageboard platform has 1 per language. Accept these exceptions?
- [decision] Is it acceptable to include rules text from sites known for hate content (4chan, Hispachan) in a released dataset?
- [unverified] All Reddit rules and URLs (C14-C27).
- [unverified] 4chan rule count and NSFW scope; Hispachan domain and rules.
- [unverified] anartist.org platform, topic and rule count; whether forum.anartist.org is Discourse.
- [unverified] Licence and terms statements (F7).
