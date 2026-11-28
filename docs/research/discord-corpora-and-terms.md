# Research: Non-Hub Discord corpora, and what Discord terms and research ethics allow
Answer: Only two openly downloadable research Discord corpora turned up outside the Hub. DISCO (programming-help servers, English, Zenodo) is the cleanest but has no Spanish. Discord Unveiled (2.05B messages, Spanish present, Zenodo) fits the schema best but is legally and ethically contested, and its dataset licence is unstated. Discord's Terms and Developer Policy ban scraping without written consent. Neither says anything about research, so any new collection needs consent or Discord's permission. The safest fallback is to keep the Discord ruleset pairing and take messages from consenting servers or non-Discord pools, recorded as a deviation.

## Findings
- **F1 [high] Discord Unveiled (Zenodo DOI 10.5281/zenodo.14658505) is the only large public corpus with Spanish and a reply schema.**
  - Citation: arXiv:2502.00627 (Feb 2025, UFMG, Brazil).
  - Size: 2.05B messages, 4.74M users, 3,167 public Discovery servers, 2015-2024.
  - Access: open Zenodo download. I could not open the record, which returned HTTP 410 (Retry-After 60), so I could not check the licence, file sizes or whether the record is still live.
  - Licence: the paper's licence is CC BY 4.0. The paper does not state a dataset licence, and its checklist marks the asset-licence item "NA".
  - Schema:
    - One JSON file per server, named by server ID, plus a servers_metadata file.
    - Message fields: `id`, `channel_id`, `author`, `content`, `timestamp` (ISO 8601), `mentions`, `attachments`, `embeds`, `reactions?`, `pinned`, `type`, `flags?`, `poll?`.
    - Reply fields: `message_reference?` and `referenced_message?`.
    - There is no server ID inside a message, so the file name supplies it.
  - Languages: from `preferred_locale`, English (US) 1,705 servers, Spanish (Spain) 144, French 136. Portuguese, Russian and German are present, with no counts.
  - Anonymization:
    - Pseudonyms from the mimesis library, applied consistently.
    - User and message IDs hashed with SHA-256 and truncated to 12 characters.
    - `global_name` removed.
    - User IDs in message text replaced by their hashes.
    - The authors state that no method guarantees anonymity.
  - Ethics: no IRB. The paper says the servers are public under Discord's terms.
  - Sources: [arXiv HTML](https://arxiv.org/html/2502.00627v1), [arXiv abs](https://arxiv.org/abs/2502.00627)
  - Support: direct

- **F2 [high] Discord objected to Discord Unveiled.**
  - Discord's spokesperson said scraping without written consent violates the ToS and Community Guidelines, that Discord was investigating, and that it would take enforcement action.
  - Discord said this holds even though identities appear protected.
  - 404 Media (21 May 2025) and Gizmodo reported this. The 404 Media text was paywalled after its introduction, so the Discord statement comes from Gizmodo.
  - Critics also say the anonymization is weak, because conversation sequences can be pieced together.
  - I could not confirm whether the dataset was taken down.
  - Sources: [Gizmodo](https://gizmodo.com/researchers-dump-2-billion-scraped-discord-messages-online-2000605471), [404 Media](https://404media.co/researchers-scrape-2-billion-discord-messages-and-publish-them-online/)
  - Support: direct

- **F3 [medium] DISCO is the cleanest open Discord research corpus, but it has no Spanish.**
  - Citation: Subash et al., "DISCO: A Dataset of Discord Chat Conversations for Software Engineering Research", MSR 2022.
  - Content: one year of public chat from four programming communities, with automatically disentangled conversations (500 manually validated). It has 28,712 conversations, 1,508,093 messages and 323,562 users.
  - Access: open Zenodo record 5909202 (v2.0.0, 27 Jan 2022). It is a single 103 MB zip.
  - Licence: "Other (Open)", with no further description.
  - Schema, anonymization and ethics: not on the Zenodo page. I could not read the PDF (compressed binary), so these are unverified.
  - Language: English is assumed from the topic. Not verified.
  - Disentangled conversation ids match the project's need for conversation ids.
  - Sources: [Zenodo 5909202](https://zenodo.org/record/5909202), [paper PDF](https://soar-lab.github.io//papers/DISCO.pdf), [Drexel record](https://researchdiscovery.drexel.edu/esploro/outputs/conferenceProceeding/DISCO-A-Dataset-of-Discord-Chat/991019173549304721)
  - Support: direct for access and licence; interpretation for the rest.

- **F4 [low] "Hateful Messages" (Fillies et al., arXiv:2309.01413) is probably not a usable pool.**
  - It has 88,395 annotated Discord messages of youth language, described as anonymized.
  - The abstract page gives no access route, dataset licence or language. The PDF was unreadable.
  - Source: [arXiv](https://arxiv.org/abs/2309.01413)
  - Support: direct for the size.

- **F5 [high] Discord's rules bar scraping without consent. Research is not carved out.**
  - ToS, as fetched on 2026-11-28. The page is headed "Effective: December 15, 2026" and "Last Updated: November 23, 2026":
    - It prohibits "scraping our services without our written consent".
    - It prohibits "using any robot, spider, crawler, scraper, or other automatic device, process, or software".
    - It prohibits "selling, licensing, or otherwise commercializing content or data obtained from our services".
    - It does not mention research.
    - It does not mention self-bots by name. The nearest clause is "unauthorized software designed to modify the services".
  - Users license their content to Discord for "providing, developing, and improving our services". That is not a licence to third parties.
  - Developer Policy, from an older GitHub copy of the policy file:
    - "You may not mine or scrape any data, content, or information available on or through Discord services."
    - "Do not use API Data for any purpose outside of what is necessary to provide your stated functionality."
    - "Do not sell, license, or otherwise commercialize any API Data or Discord services."
    - "Obtain consent before initiating processes on a user or server's behalf."
    - Research and ML training are not addressed in that copy.
  - The current support-dev pages returned HTTP 403, so the current Developer Policy and Developer Terms were not read directly. Gizmodo reports the scraping ban has existed since at least 2020.
  - Sources: [Discord ToS](https://discord.com/terms), [Developer Policy (GitHub copy)](https://raw.githubusercontent.com/discord/discord-api-docs/48d3c2d324796d8236355262ace3b22c1d29acb0/docs/policies_and_agreements/Developer_Policy.md), [Gizmodo](https://gizmodo.com/researchers-dump-2-billion-scraped-discord-messages-online-2000605471)
  - Support: direct

- **F6 [medium] A new ToS takes effect on 15 Dec 2026, so re-read it before submission.**
  - Discord's post of 23 Nov 2026 announces updated terms effective 15 Dec 2026.
  - It also announces "Channel Messages", which lets messages from public channels in Discoverable servers appear on the web. Admins choose the channels, and members can opt out of their own messages.
  - I did not review the full new text.
  - Source: [Discord policy updates](https://discord.com/safety/important-policy-updates)
  - Support: direct

- **F7 [medium] Ethics practice favours consent, or at least treating Discord as semi-private.**
  - Margheim (Fandom | Cultures | Research, 2026) got admin consent first, then ran a Q&A and a server poll, and argues the most ethical model foregrounds consent. The server was invite-only.
  - An AoIR list post treats servers as semi-private and does not quote them. It suggests wording such as "collecting posts from an online message board" for IRB applications.
  - An ISD report says contract-law concerns stopped systematic Discord collection. I only saw a search snippet for this, so it is low confidence.
  - Discord Unveiled shows the opposite practice: public-server scrape, hashed IDs, no IRB, no consent.
  - Sources: [Margheim](https://journals.uni-marburg.de/fcr/article/view/8972), [AoIR list thread](https://lists.aoir.org/archives/list/air-l@lists.aoir.org/thread/GU6IOGVK3WV5B4LNIWO33VI5HHHFSXBB/), [ISD report](https://www.isdglobal.org/wp-content/uploads/2023/04/Researching-the-Evolving-Online-Ecosystem_Telegram-Discord-Odysee.pdf)
  - Support: direct for Margheim; low for the others.

- **F8 [low] Fallback options.**
  - Option A: use the Discord server rulesets (pairing claim kept) with messages from consenting servers or from other pools. This is inference.
  - Option B: use DISCO or a Discord Unveiled subset as the pool, with no per-server claim that the messages come from the paired server.
  - Option C: run an opt-in bot on consenting servers. Discord's "Obtain consent before initiating processes on a user or server's behalf" clause supports this. It is not research-specific permission, so confirm it with Discord, and the Message Content intent requirements were not checked.
  - Support: inference

## Contradictions
- Discord Unveiled's authors say public-server data is acceptable under Discord's terms. Discord says scraping without written consent violates the ToS (F2). The paper does not state a dataset licence, only CC BY 4.0 for the paper itself.
- The arXiv abstract says data were collected "through Discord's public API". Discord's spokesperson says user accounts scraped discoverable servers. The sources are secondary.

## Missing evidence
- Current status and licence of the Discord Unveiled Zenodo record (HTTP 410). Retry or check manually.
- DISCO schema, anonymization, languages and ethics statement (PDF unreadable).
- The current Developer Policy and Developer Terms text (403). No explicit Discord research-access programme was found.
- Any Spanish-specific Discord corpus. None found. This is a limit of the search, not proof that none exists.
- Other academic Discord corpora. Only one general search was run, so coverage is incomplete.
- Formal IRB or ethics guidance documents such as AoIR 2019. Not fetched.

## Sources
- Kept: arXiv 2502.00627 HTML (https://arxiv.org/html/2502.00627v1): primary for schema, anonymization and ethics.
- Kept: Discord ToS (https://discord.com/terms): primary.
- Kept: Developer Policy GitHub copy: primary, older version.
- Kept: Gizmodo, 404 Media: secondary, for Discord's statement.
- Kept: DISCO Zenodo record, Margheim article, Discord policy-updates post.
- Kept as leads only: AoIR list thread, ISD report.
- Rejected: redact.dev blog (vendor advocacy) and conductatlas.com (aggregator).
- Not cited: IBM, ACL Anthology and Kummerfeld IRC corpus (IRC, not Discord).

## Not covered
- Check against the code: how the pipeline reads the Hub dataset's fields, since Discord Unveiled's `referenced_message` and hashed IDs map to a different schema.
- Spanish share: the figures above are counts of servers, not messages.
- Legal advice, and your university's IRB and ethics rules.
- The proposal text of section 4.6.

## Ranked shortlist
1. **DISCO** (open, low risk). Risks: no Spanish, a technical domain that is not typical of moderated communities, an unclear licence ("Other (Open)"), and possible scraping provenance. Record as a deviation: replacement pool, English only, with a Spanish gap.
2. **Option A or C with consent** (Discord ruleset pairing kept). Risks: effort, a small pool, and no Spanish guarantee. Record: the data source and the consent procedure.
3. **Discord Unveiled, Spanish subset** (best schema and Spanish coverage). Risks: Discord's enforcement stance, a possible takedown, weak anonymization, an unstated licence, and an ethics objection. Record as a deviation: use it only with an IRB or ethics note, do not redistribute any content, and keep the DVC pool private.
4. **A different pool plus Discord rules only.** Risks: weakens the Discord pairing claim.

## Open questions
- [decision] Which option? Option 3 gives the best Spanish and schema but is the riskiest.
- [unverified] Whether the Discord Unveiled Zenodo record is live, and its licence.
- [unverified] DISCO schema, anonymization and language.
- [unverified] The current Developer Policy wording, which could not be fetched (403).
