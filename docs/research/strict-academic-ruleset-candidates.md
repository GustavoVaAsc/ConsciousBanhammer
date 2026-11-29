# Research: strict / academic community ruleset (Spanish first, English fallback) for the corpus
Answer: inconclusive: I could not retrieve verbatim rule text for any candidate. The WebFetch tool is blocked for reddit.com, old.reddit.com, es.stackoverflow.com and web.archive.org, and it returns a small model's summary and refuses verbatim reproduction (it cites a 125-character quote limit). Candidates and URLs are listed below. The text must be pulled with a plain HTTP client (curl) outside this tool.

## Findings
- **F1 [medium] r/AskHistorians is the strongest strict academic candidate (English fallback), but I could not get its rule text.**
  Sources: [Wikipedia: AskHistorians](https://en.wikipedia.org/wiki/R/AskHistorians), search snippets of mirror pages (not opened)
  Support: interpretation
  Moderator "Rules Roundtable" posts cover civility (rule 1), basic-facts questions, speculation and "informed, complete answers". A mirror of the rules wiki says "All users are expected to behave with courtesy and politeness at all times" (search snippet only). Canonical URL: https://www.reddit.com/r/AskHistorians/wiki/rules. The JSON endpoint https://www.reddit.com/r/AskHistorians/about/rules.json gives each rule as short_name and description. This is the best way to get verbatim text and the fetch date. Check Reddit's terms and API/data-use terms before redistributing the text in a corpus.
- **F2 [low] No Spanish-language equivalent of r/AskHistorians or r/askscience was found.**
  Two searches returned nothing relevant. This is a failure to find, not evidence that none exists. r/preguntaleareddit, r/AskLatinAmerica and similar were not verified, and I do not know whether their rules are strict.
- **F3 [medium] Stack Overflow en español (es.stackoverflow.com) is a viable Spanish strict-ish candidate, but I could not read it.**
  Sources: [unofficial copy of /help/conduct, HTTP 503 on fetch](https://ccedu.netlify.app/hoki-https-es.stackoverflow.com/help/conduct), search snippet
  Support: interpretation
  A search snippet of an unofficial copy of the Spanish code of conduct shows it covers behaviour and a "comportamiento inaceptable" section. It also covers quality standards for questions and answers. Official URLs to fetch with curl: https://es.stackoverflow.com/conduct (the network Code of Conduct, in Spanish) and https://es.stackoverflow.com/help/on-topic. Stack Exchange user content is CC BY-SA, but the site/help pages' terms need checking. Many of its rules are about quality and topic, so a single message can break them. The Stack Exchange Code of Conduct (English, R7) is at https://docs.google.com/document/d/1G1BpL_G_m6F5LIPMUZVcLejSPFTb3XbI_69X8fQSZAk/mobilebasic (not opened).
- **F4 [low] The CCSS Discord Code of Conduct (Carleton University) is a real university student Discord ruleset with an explicit strike system, but it is not Spanish.**
  Sources: [CCSS Discord Code of Conduct](https://ccss.carleton.ca/discord/rules)
  Support: direct (summary only)
  The fetch gave a summary, not verbatim text. Rules include no sharing of graded-work solutions (academic dishonesty), no political or religious debates, no disrespect of staff or TAs, no NSFW content, no spam or unapproved self-promotion, and moderator obedience. Strikes: warning or mute, then a 24-hour mute, then an indefinite ban; moderators can apply harsher penalties and appeals go to the CCSS President. It is English, public, has a stable URL, and each rule can be broken by one message, which fits the requirements. It is the best strict university Discord candidate found. Date and terms not found.
- **F5 [low] Spanish-language university community norms exist, as PDFs I could not decode.**
  Sources: [UNED code of conduct (community)](https://www.uned.es/universidad/facultades/dam/jcr:8f91d918-7806-4648-857a-cf83cd2c89ab/codigo-conducta-comunidad.pdf), [UNED normas comunidad](https://www.uned.es/universidad/facultades/dam/jcr:d8825d16-de78-40a2-b3f2-0b8b0aa52d5d/normas-comunidad.pdf)
  Support: inference
  Both are Google-Docs-exported PDFs of 1-2 pages. A search summary says they govern a UNED student community on Telegram, not Discord. The summary says insults, disrespect and harassment are not tolerated and that admins give a warning first for minor breaches. I could not read the text, the date or the terms. They need manual reading and are probably short.
- **F6 [medium] Spanish Wikipedia "Wikipedia:Etiqueta" is a poor fit.**
  Sources: [Wikipedia:Etiqueta](https://es.wikipedia.org/wiki/Wikipedia:Etiqueta)
  Support: direct
  The page is CC BY-SA 4.0, last edited 2025-09-15, and quoting is clearly allowed. But it is mild and advisory (no personal attacks, don't alter others' comments), not a strict enforceable list. Its wikitext is freely downloadable. It could serve as a licence-clean fallback only.

## Contradictions
none

## Missing evidence
- The verbatim text of any candidate (all four fetch routes failed: blocked host, summary-only tool, undecodable PDFs, mirror SSL/hosting errors).
- Any Spanish subreddit or Spanish university Discord ruleset that is strict. I found none.
- Terms of use for quoting each site's rules (Reddit, Stack Exchange, Carleton CCSS).

## Sources
- Kept: Wikipedia AskHistorians (https://en.wikipedia.org/wiki/R/AskHistorians): background only
- Kept: CCSS Discord Code of Conduct (https://ccss.carleton.ca/discord/rules): summary only
- Kept: Wikipedia:Etiqueta (https://es.wikipedia.org/wiki/Wikipedia:Etiqueta): licence and date, summary only
- Kept: UNED PDFs: leads only, undecoded
- Rejected: ccedu.netlify.app copy of the SO en español conduct page: unofficial mirror, returned 503
- Rejected: lr.in.psf.lt / lr.eu.psf.lt / axebps-redlib.hf.space mirrors: TLS error or a placeholder page, and unofficial
- Rejected: ionos / digitaltrends / adaptlypost search hits: generic Reddit articles, no rule text

## Not covered
- Checking how the corpus loader handles these texts; the tooling limits are the main blocker, not the code.
- Whether a ruleset of this length and type fits the corpus format.

## Open questions
- [decision] Choose the route: (a) Spanish: es.stackoverflow.com conduct plus on-topic pages, fetched by curl; (b) English: r/AskHistorians via about/rules.json fetched by curl with a descriptive User-Agent. This needs the orchestrator or user to run curl, since my tools cannot return verbatim text. The Spanish option is preferable for balance, but only if its text is rule-like enough.
- [unverified] That no strict Spanish Reddit or Discord ruleset exists. Only two searches were made.
- [unverified] The terms for quoting the Reddit, Stack Exchange and CCSS rules in a research corpus.
