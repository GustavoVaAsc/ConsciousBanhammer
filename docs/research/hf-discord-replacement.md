# Research: Hugging Face Hub Discord datasets that can replace jef1056/discord-data
Answer: No Hub dataset meets every requirement. The best fit is fvdfs41/Discord-Unveiled (CC-BY-4.0, ~2B messages, en/es/fr/pt, hashed ids, reply references and channel ids in the raw Discord API schema). It ships as per-server JSON, not Parquet, and its collection is a ToS grey area. The best clean-schema fallback is Banodoco/discord-archive (reply `reference_id`, channel id, hashed ids, opt-outs honoured). It is English-only, ~1M messages, with licence "other". Check the licence before using it.

## Findings
- **F1 [high] jef1056/discord-data was most likely a Kaggle dataset, not a Hub one.** A search surfaced the GitHub project `jef1056/clean-discord` (a search-result snippet, not opened; the page fetch returned 403). The snippet says it cleans a ~300M-message dataset produced with DiscordChatExporter, and links kaggle.com/jef1056/discord-data. No Hub mirror, rename or paper citation turned up. This is consistent with the Hub 404/401. Confidence is medium because the primary page was not read.
  Sources: [awesome.ecosyste.ms clean-discord entry (via search snippet)](https://awesome.ecosyste.ms/projects/github.com%2Fjef1056%2Fclean-discord)
  Support: interpretation

- **F2 [high] fvdfs41/Discord-Unveiled is the only Hub candidate with Spanish content, a paper and usable structure.**
  - Licence: CC-BY-4.0 (the paper itself gives no dataset licence; the Zenodo DOI is "subject to appropriate terms of use"). Not gated, but tagged not-for-all-audiences. Size is 1B<n<10B, ~2.05B messages from 3,167 public servers, 2015-2024. SHA 045d40ae230d5b6f8f93dcc54b02c97d839adf1d, last modified 2025-06-09.
  - Format: one JSON file per server, named by server id, plus servers.json. This is not Parquet, so `allow_patterns` must select server files and you must convert them yourself.
  - Schema (paper): id, channel_id, timestamp (ISO 8601), author, content, type, flags, pinned, tts, mentions, reactions. Reply links come via `message_reference` and `referenced_message`. The text mentions an isBot flag but Table 4 omits it, so check a real file.
  - Language: by server `preferred_locale`, en-US 1,705 servers, es-ES 144 servers (~4.5% of servers, my calculation), French 136, then pt, ru, de. This is server-level locale, not message-level language ID.
  - Collection: the paper says Discord's public API, Discovery endpoint, 10% random sample of 31,673 servers, 17 Dec 2024 to 2 Jan 2025. It does not say whether a user token or bot was used, so whether this breaks the ToS or Developer Policy is undetermined. The authors assert public servers are covered by the ToS.
  - Anonymization: usernames replaced by mimesis pseudonyms, user and message ids SHA-256 hashed and truncated to 12 chars (deterministic, so links survive), global_name dropped, ids in content regex-replaced. The paper itself says full anonymity is not guaranteed. A derivative card (F3) warns that more PII removal is needed.
  - Paper: arXiv 2502.00627 (ICWSM 2025).
  Sources: [HF API](https://huggingface.co/api/datasets/fvdfs41/Discord-Unveiled), [paper](https://arxiv.org/html/2502.00627v1), [HF card](https://huggingface.co/datasets/fvdfs41/Discord-Unveiled)
  Support: direct (paper and API metadata); interpretation for the 4.5% figure

- **F3 [medium] Derivatives of Discord-Unveiled.**
  - ManBib/Discord-Unveiled-Extracted: MIT tag, CSV, ~92 GB, ~935M estimated rows. Columns are only timestamp, user_id, username, content. It has no reply id and no channel id (channel only by per-channel file). Bots were removed and FastText kept English only, imperfectly. The usernames are kept as-is. It was last modified 2025-08-27. The card says nothing about Discord terms or consent. It is unsuitable for pairing messages with parents.
  - SaisExperiments/Discord-Unveiled-Compressed: CC-BY-4.0, SHA 3d3053f1b951617a5b560c0025affc6261b6ffe1, 2025-05-25. It is a zstd tar of the original JSON (~118 GB stored, ~2 TB uncompressed), with no Parquet. The card says collection followed Discord ToS and warns the data needs extensive cleaning and PII removal. Use it only as a mirror.
  - Plasmoxy/Discord-Unvelied-Extracted-Backup and Plasmoxy/discord-unveiled-mini-chunks-v2 also exist (listing only; not inspected).
  Sources: [ManBib card](https://huggingface.co/datasets/ManBib/Discord-Unveiled-Extracted), [Compressed API](https://huggingface.co/api/datasets/SaisExperiments/Discord-Unveiled-Compressed), [Compressed README](https://huggingface.co/datasets/SaisExperiments/Discord-Unveiled-Compressed/blob/main/README.md)
  Support: direct

- **F4 [high] Banodoco/discord-archive is the cleanest schema, but it is English-only, community-specific (AI-art) and small.**
  - Columns: text, id, created_at, edited_at, `reference_id` (parent message), thread_id, author{id}, channel{id,name,category_id,nsfw}, attachments, and reaction counts. There is no bot flag, because bots are excluded by default (8,440 skipped).
  - Size: ~1.08M messages, 524 MB. Format is train.jsonl (the Hub auto-converts to Parquet at refs/convert/parquet). SHA 1b0bb8e5b65749e6a231a07fb33deb63ac42bfc0, last modified 2026-05-14.
  - Licence is `other` and the card gives no terms (the licence text must be read before research use). Not gated.
  - Anonymization: ids hashed by default, attachment URLs excluded, authors who opted out (allow_content_sharing=false) excluded (8,311 messages skipped). Collected by an exporter on one guild, apparently by the guild's own operators (inference from the opt-out mechanism), which is the least ToS-risky route among the candidates. No paper.
  - Language: English.
  Sources: [HF card](https://huggingface.co/datasets/Banodoco/discord-archive), [HF API](https://huggingface.co/api/datasets/Banodoco/discord-archive)
  Support: direct; ToS point is inference

- **F5 [high] mookiezi/Discord-Dialogues does not fit the needs.** Apache-2.0, not gated, SHA a8b2294bd5b4acfe4ce537b688e7eee111c50fe2, 2025-09-14, one train.parquet. Columns are only text (ChatML), tokens, turns, characters and words. There are no ids, timestamps or channel ids. Data is 7.3M two-author exchanges, human-only, with links and PII filtered, mostly English. The card says collection followed Discord's ToS but gives no method. It does give a filtering pipeline (repos named on the card). It is dialogue pairs only, so you cannot get conversation structure back. The same author's mookiezi/Discord-OpenMicae and forks (aaronmoo12, mooaoeu, RyanStudio, fox3000foxy) are derivatives. fox3000foxy/Discord-Dialogues-FR is French (language tag missing; not inspected).
  Sources: [card](https://huggingface.co/datasets/mookiezi/Discord-Dialogues), [API](https://huggingface.co/api/datasets/mookiezi/Discord-Dialogues)
  Support: direct

- **F6 [high] llmtraining-scraper/discord-messages is text only.** MIT, not gated, SHA 60b7c652dcf82ec280b33c50cd3ac6e4863fba7e, 2026-08-10, one messages_only.txt with ~6.2M lines. All user, server and channel ids and timestamps were removed. English. Collection is undescribed ("public Discord servers") and no ToS statement or consent is given. Unusable for parent pairing. Reject.
  Sources: [card](https://huggingface.co/datasets/llmtraining-scraper/discord-messages), [API](https://huggingface.co/api/datasets/llmtraining-scraper/discord-messages)
  Support: direct

- **F7 [medium] taesiri/DiscordCrawlerDumps, hudsongouge/Open-Discord, breadlicker45/discord-chat and KaraKaraWitch/Discordian are poor fits.**
  - taesiri/DiscordCrawlerDumps: no licence and no card. SHA b873a876bea0f86820f084bcb0e36846d10e3b3f, 2024-12-30. Daily CSVs per server/channel, mostly image-generation bot channels (Midjourney/Niji-style prompts). Crawled by an unspecified crawler. Reject.
  - hudsongouge/Open-Discord: licence MIT in metadata, card template unfilled. SHA 4a117b9672c9b1172911f3edac93f332261bebf7, 2025-03-07. About 300 per-channel JSON files from a few tech/AI servers. English. Anonymization and collection undocumented. Reject.
  - breadlicker45/discord-chat: no licence, no card. One CSV (10K-100K rows), 2023-06-27. SHA 026fb8a5e87754389c3dd448550d4765d020afd2. Reject.
  - KaraKaraWitch/Discordian: no licence, card is "Ping! 2". 7z archives of ~10 named servers (OldData). SHA 4cecdd276e8cc39704efa09cc6b17f37a8d945b1, 2023-09-13. Contents unverified. Reject.
  Sources: [taesiri API](https://huggingface.co/api/datasets/taesiri/DiscordCrawlerDumps), [Open-Discord API](https://huggingface.co/api/datasets/hudsongouge/Open-Discord), [breadlicker45 API](https://huggingface.co/api/datasets/breadlicker45/discord-chat), [Discordian API](https://huggingface.co/api/datasets/KaraKaraWitch/Discordian)
  Support: direct for metadata; interpretation for the verdict

- **F8 [low] Other Hub Discord datasets seen in a downloads-sorted search (not inspected).** KvaytG/russian-discord-chat-logs (Russian), Plasmoxy/DiscordSum, Banodoco-like community exports, and scam/prompt/Midjourney datasets. None is tagged es. A search for Spanish Discord chat on the Hub returned only Discord-Unveiled variants. — [Hub search API](https://huggingface.co/api/datasets?search=discord&limit=100&sort=downloads&direction=-1) — inference

- **F9 [low] Self-bot and ToS risk.** I found no source saying any candidate used a self-bot. The Discord-Unveiled paper says only "public API" and the ToS-compliance claims on cards are the authors' own. Whether bulk Discovery-based collection complies with Discord's Developer Policy was not checked at Discord's own pages, and I opened no 404 Media coverage past its paywalled lead. A "Searchcord" tool is reported there, built on a different dataset, showing non-anonymized histories. — [404 Media](https://404media.co/researchers-scrape-2-billion-discord-messages-and-publish-them-online/) — inference

## Contradictions
- Discord-Unveiled tags: "1B<n<10B" (API for fvdfs41) against "n<1K" (Compressed repo, which only exposes an example file). The Compressed card also lists es in tags while the card text does not break down languages.
- The paper mentions an "isBot" flag, but Table 4 does not list it (paper only, unresolved).
- Discord-Dialogues card: "reduced by about 75%" and "7.5% remains" conflict.
- llmtraining-scraper: row counts differ across page sections (6.20M, 6.22M and 6.218M); its size tag 1M<n<10M conflicts with the card's 10M<n<100M.

## Missing evidence
- The actual per-message JSON of Discord-Unveiled (isBot, message_reference presence, and whether any `lang` field exists) was not opened. Fetch one server file, such as 1011238001814282260.json, or the `servers.json` sample.
- The real Spanish message share was not measured. Only server locale counts are known.
- Banodoco "other" licence text and its README were not read in full.
- The primary Kaggle page for jef1056/discord-data (not fetched; Kaggle is outside "Hub only").
- Discord's current Developer Policy and ToS text on bulk collection was not reviewed (out of angle).

## Sources
- Kept: HF API metadata pages for each repo (huggingface.co/api/datasets/...): primary for licence, gating, SHA, date. Readings are of date 2026-11-28.
- Kept: https://arxiv.org/html/2502.00627v1 : primary paper for Discord-Unveiled (collection, anonymization, schema, languages).
- Kept: https://huggingface.co/datasets/Banodoco/discord-archive , https://huggingface.co/datasets/mookiezi/Discord-Dialogues , https://huggingface.co/datasets/ManBib/Discord-Unveiled-Extracted , https://huggingface.co/datasets/SaisExperiments/Discord-Unveiled-Compressed/blob/main/README.md , https://huggingface.co/datasets/llmtraining-scraper/discord-messages : dataset cards.
- Kept (weak): https://awesome.ecosyste.ms/projects/github.com%2Fjef1056%2Fclean-discord : search snippet only; the fetch returned 403.
- Kept (weak): https://404media.co/researchers-scrape-2-billion-discord-messages-and-publish-them-online/ : paywalled excerpt.
- Rejected: socket.dev, npm and pypi `discord-data` packages: unrelated.

## Not covered
- Whether the repo's ingest can stream the 2B-message JSON files (Unveiled is hundreds of GB, so a subset of server files must be picked with `allow_patterns`; check the code's handling of JSON versus Parquet).
- Language ID of the pool (the code may need its own en/es detection).
- Licence/ToS legal review; the orchestrator should decide on this.
- Datasets off the Hub (Kaggle original, Zenodo DOI 10.5281/zenodo.14658505 for Discord-Unveiled).

## Open questions
- [decision] Accept Discord-Unveiled (JSON, ToS grey area, has es) as primary, or take Banodoco (cleaner provenance, English only) plus a Spanish source from Unveiled?
- [unverified] Whether Discord-Unveiled messages carry `isBot` and `message_reference` in the released files.
- [unverified] That jef1056/discord-data was Kaggle-only (the GitHub README was not read; only a search snippet).
- [unverified] Banodoco licence terms ("other").

## Ranked shortlist
1. fvdfs41/Discord-Unveiled @045d40ae (CC-BY-4.0): only candidate with Spanish (~144 es-ES servers plus other Spanish locales), channel ids, timestamps, hashed ids and a reply reference. Costs: per-server JSON conversion, residual PII, ToS grey area, and the dataset is flagged not-for-all-audiences. Mirror SaisExperiments is the same data but compressed (worse for `allow_patterns`).
2. Banodoco/discord-archive @1b0bb8e5 (licence other): best structured schema (`reference_id`, channel, thread, ISO timestamps, opt-out handling). English only, one community, ~1M messages. Use for a clean English parent-pairing test set.
3. ManBib/Discord-Unveiled-Extracted (MIT tag, CSV/Parquet auto-converted): easy format but no reply or channel id and English only, with 92 GB. Use only if channel order alone is acceptable.
4. mookiezi/Discord-Dialogues @a8b2294b (Apache-2.0): clean Parquet and good licence, but no ids and no timestamps, only already-paired exchanges. Useful as parent/reply pairs, not as a pool with context.
Rejected: llmtraining-scraper, taesiri, hudsongouge, breadlicker45, KaraKaraWitch.
