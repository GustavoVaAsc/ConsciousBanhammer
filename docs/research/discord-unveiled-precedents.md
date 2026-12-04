# Research: Precedents and consequences after Discord Unveiled and comparable scraped Discord datasets
Answer: I found no documented takedown, sanction or legal letter against the Discord Unveiled authors, the HF mirror or any downstream user. Discord only said it was "investigating". The one documented enforcement (account bans plus the site going offline) hit Spy.pet, a commercial scraper. I found no downstream papers and no student-use guidance, so those parts are open.

## Findings
- **F1 [high] Discord's only public reaction is a statement that it was investigating and may take enforcement action. No follow-up found.**
  Sources: [Gizmodo, May 2025 via search summary](https://gizmodo.com/researchers-dump-2-billion-scraped-discord-messages-online-2000605471), [404 Media, 21 May 2025](https://404media.co/researchers-scrape-2-billion-discord-messages-and-publish-them-online/)
  Support: direct for the statement. Absence of follow-up is my inference from searches that found nothing, so it is medium at best.
  (The 404 Media extract was paywalled and did not itself show the Discord quote. The quote comes from search summaries of Gizmodo/404.)
- **F2 [high] The paper's own data-handling description.** Data came from the Discovery feed (random 10%, 3,167 servers), was collected 17 Dec 2024 to 2 Jan 2025 via the public API, and was hosted on Zenodo (DOI 10.5281/zenodo.14658505). Usernames are replaced with mimesis pseudonyms, and user and message IDs with truncated SHA-256 hashes. `global_name` was removed and IDs inside message text were hashed. The paper reports no consent from individual users and no IRB. It relies on "public under Discord's terms". It says no anonymization is absolute. The dataset licence is not specified ("subject to the appropriate terms of use"), and CC BY 4.0 applies to the paper.
  Sources: [arXiv HTML v1](https://arxiv.org/html/2502.00627v1)
  Support: direct (via a fetch extract). Confidence: high.
- **F3 [medium] The HF mirror is live as of this check, owned by the personal account `fvdfs41`.** It is flagged "Not-For-All-Audiences / sensitive content", tagged cc-by-4.0, and shows no takedown notice. Its date, community discussions and relation to the authors were not visible. The Zenodo 410 from your earlier check is not confirmed here. I could not re-check Zenodo, and a search found no report of removal.
  Sources: [HF dataset page](https://huggingface.co/datasets/fvdfs41/Discord-Unveiled)
  Support: direct for what the page showed. The authors' relationship to the mirror is unknown.
- **F4 [medium] Other derivative HF repos exist, so the mirror is not unique.** `Plasmoxy/discord-unveiled-mini-chunks-v2` and `Plasmoxy/DiscordSum` (tagged Discord Unveiled), as seen in search results only. `taesiri/DiscordCrawlerDumps` is a separate raw crawler dump. None of these was opened.
  Sources: [search result: Plasmoxy mini-chunks](https://huggingface.co/datasets/Plasmoxy/discord-unveiled-mini-chunks-v2/blob/main/1003565509012365352_chunks.csv)
  Support: interpretation. Confidence: low to medium.
- **F5 [high] The closest enforcement precedent is Spy.pet (April 2024).** It was a site that sold searchable scraped messages. Discord banned accounts it believed were affiliated with it and said it was "considering appropriate legal action". The site went offline, confirmed by its admin on Telegram rather than by Discord. No further legal steps are reported. The page was last updated April 2026.
  Sources: [Bitdefender](https://www.bitdefender.com/en-us/blog/hotforsecurity/discord-takes-down-spy-pet-website-that-harvested-data-from-hundreds-of-millions-of-users), [TechRadar](https://www.techradar.com/pro/security/spypet-data-harvester-taken-down-by-discord)
  Support: direct. Confidence: high. The target was a commercial operator, not a dataset user.
- **F6 [medium] Platform terms.** The Developer Policy version I could read (a pinned GitHub copy of the policy; its date is unknown, and the live page returned 403) says "You may not mine or scrape any data, content, or information available on or through Discord services". It also says API data may be used to improve an app only if aggregated or de-identified, and bars disclosing API data to ad networks or data brokers and selling or licensing it. The extract found nothing on ML, AI or research. Gigazine and a search summary claim the developer policy restricts AI training on API content. I could not confirm that wording. Discord's policy FAQ says it does not allow AI companies to train models on users' messages, but that is Discord's statement about its own products and policy, not a clause I read. The policy binds developers and API users. Whether it reaches a third party holding a copy is a legal question outside this angle.
  Sources: [pinned Developer_Policy.md](https://raw.githubusercontent.com/discord/discord-api-docs/48d3c2d324796d8236355262ace3b22c1d29acb0/docs/policies_and_agreements/Developer_Policy.md), [Gigazine](https://gigazine.net/gsc_news/en/20250522-discord-scrape-publish-2-billion-message)
  Support: direct for the quotes. The inference about reach is mine. Confidence: medium.
- **F7 [medium] Comparable academic corpus DISCO (Carleton and Drexel, Zenodo v2.0.0, 27 Jan 2022)** is an open-licensed ("Other (Open)") Discord chat corpus for software-engineering research. The Zenodo page shows no takedown and no consequences for users. I did not read its paper's ethics statement.
  Sources: [Zenodo DISCO](https://zenodo.org/record/5909202)
  Support: direct. Confidence: medium.
- **F8 [low] A 2026 leak claim** (1.8 billion messages on a hacking forum) is reported by TechRadar and Cybernews. It is a different incident, not a researcher dataset, and I found no confirmed Discord response. It shows that Discord-data incidents are still active news.
  Sources: [TechRadar](https://www.techradar.com/pro/security/discord-hackers-claim-to-have-leaked-billions-of-messages-as-millions-of-users-targeted-heres-what-we-know)
  Support: direct. Confidence: low.

## Contradictions
- Gigazine (May 2025) says the developer policy restricts AI training on API message content. The policy text I read does not mention AI. The version or the wording is unresolved.
- The Zenodo 410 from your earlier check has no corroboration here. A search found no report of removal.

## Missing evidence
- Downstream use (sub-question 2). Searches found no papers or theses using the dataset, and no data-handling statements, takedown requests or IRB notes. I did not use Semantic Scholar or Google Scholar citation lists, which I could not reach. The orchestrator can check the "cited by" list for arXiv 2502.00627.
- Any statement by the authors or UFMG, or any ethics-board response.
- Any follow-up Discord enforcement after May 2025.
- Account bans or letters for researchers who used scraped datasets. I found none documented, and I did not find evidence on whether any exist.
- Venue or university guidance on scraped platform data in course projects or theses (sub-question 5). Not searched for lack of budget.
- Discord's current Developer Terms, which I could not read (403 on support-dev.discord.com), and anything specific to LLM API processing.
- DISCO paper ethics section, older Kaggle and HF Discord corpora.

## Sources
- Kept: arXiv HTML v1 (https://arxiv.org/html/2502.00627v1): primary, for the ethics and hosting claims.
- Kept: HF page (https://huggingface.co/datasets/fvdfs41/Discord-Unveiled): primary, but the extract was thin.
- Kept: Bitdefender and TechRadar on Spy.pet: secondary press, with the date shown.
- Kept: pinned Discord Developer_Policy.md on GitHub: primary but undated and possibly outdated.
- Kept: Zenodo DISCO record: primary.
- Kept: Gizmodo, 404 Media, Gigazine: press. Gizmodo returned 403, and I used it only through search summaries. 404 Media was paywalled.
- Rejected: Plasmoxy and taesiri HF pages: not opened, so only used as leads.
- Rejected: Cybersecuritynews/Cybernews on the breach claim: unrelated incident.

## Not covered
- Legal analysis, by design.
- Check against the code and repository: whether the sample really comes from the fvdfs41 mirror and whether any other copy is used. Also check the actual data flow to RunPod and the LLM API.
- Inference for the decision: no precedent shows harm to downstream users, but the absence of evidence is weak. Discord acted only against a commercial operator. Sending the text to a third-party LLM API is an extra disclosure, and the policy text I read does not address it. The data is already anonymized per F2, but message text can still identify people. Minimizing that exposure (a small sample, an API with zero-retention terms, no text in the repository) is low-cost. This is my inference, low confidence.

## Open questions
- [unverified] Zenodo record status (the earlier HTTP 410) and why it was removed, if it was.
- [unverified] Who owns `fvdfs41`, and whether the authors authorized the mirror.
- [unverified] Whether any paper or thesis built on Discord Unveiled, and whether any of them faced a request from Discord.
- [unverified] Whether Discord's Developer Terms or Policy now contain an AI-training clause (the Gigazine claim).
- [decision] Whether to spend another round on citation lists and on university or venue guidance for scraped data (sub-questions 2 and 5), which this run did not reach.
