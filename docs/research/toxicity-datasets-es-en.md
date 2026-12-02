# Research: Spanish and English labelled toxicity/offensive/hate datasets to enrich a moderation message pool, with licences and terms
Answer: Shortlist CAD (en, Reddit threads with parent ids), Civil Comments (en, CC0, graded scores), OffendES (es, gated, YouTube comments), DETOXIS/NewsCom-TOX (es, news comments, toxicity level 0-4) and optionally EXIST or HatEval (es/en, request or form). The only verified thread-context set is CAD, and the Spanish thread-context claim for DETOXIS is unverified. Licence terms for several are ambiguous or unstated and must be recorded as such.

Depth: standard. Several fetches timed out, so some rows rest on search snippets or my background knowledge and are marked low.

## Findings
- **F1 [high] CAD (Contextual Abuse Dataset) is the best thread-context source (English only).**
  Reddit; each utterance is a post title, post body or comment. `conversation_id` identifies the thread and `reply_to` gives the parent id, so a parent message is available. Zenodo DOI 10.5281/zenodo.4881008, published 2021-05-31, v1.0 and v1.1. v1.1 corrects primary/secondary categories of 95 entries, so pin v1.1. File data.zip, 663 MB (includes models and outputs). The Zenodo README says the data are "freely available". No named licence was seen in the extract; the CC-BY seen belongs to the paper copy. Taxonomy (from my memory of the paper, low): Identity-directed, Affiliation-directed, Person-directed, Counter speech, Non-hateful slurs, Neutral. About 25k entries, roughly 27% abusive (low). No severity scale, so the judge must assign severity. Reddit text is included directly (no rehydration).
  Sources: [Zenodo 4881008](https://zenodo.org/records/4881008), [ConvoKit CAD](https://convokit.cornell.edu/documentation/cad.html), [NAACL 2021 paper](https://aclanthology.org/2021.naacl-main.182)
  Support: direct for context, versions and size; the missing licence is an absence in the extract only. Record as "licence not stated in extract" and re-check the record page.

- **F2 [high] Civil Comments / Jigsaw (English) is CC0 and has graded scores.**
  HF `google/civil_comments`, CC0 1.0 (the page says the comment text is CC0 too), 1,999,514 rows (train 1,804,874, validation 97,320, test 97,320), parquet about 415 MB. Seven float scores 0-1: toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit. News-site comments (about 50 sites, 2015-2017). There is no parent message. The scores map naturally onto severity bands (for example toxicity >= 0.5 as 1-2, severe_toxicity high as 3), but they are crowd fractions, not severities. No last-update date on the page. Known issues (low, from memory): identity-term bias, and low severe_toxicity prevalence.
  Sources: [HF google/civil_comments](https://huggingface.co/datasets/google/civil_comments)
  Support: direct

- **F3 [high] OffendES (Spanish) is on HF but gated and its licence is internally contradictory.**
  `SINAI/OffendES` (also `fmplaza/offendes`, gated with a contact-info form). The sidebar says cc-by-nc-sa-4.0 and the text section says Apache-2.0, and the page does not resolve this. Treat it as the stricter CC BY-NC-SA 4.0 for academic use only. The SINAI page for the derived OffendES_spans says "Do not redistribute" and free for research. Size 16,710 train, 100 validation, 13,606 test (about 30k). Labels: NO, NOE (non-offensive with expletives), OFP (offensive to a person), OFG (offensive to a group). Columns: comment_id, influencer, comment, label, influencer_gender, media. The source is comments on Spanish influencers' YouTube/Instagram/Twitter posts, with no parent context. OFP+OFG is about 2,263 train and 1,615 test. No Zenodo record was found. Mapping: NOE could be a benign hard negative; OFP vs OFG is not a severity.
  Sources: [HF SINAI/OffendES](https://huggingface.co/datasets/SINAI/OffendES), [OffendES paper](https://aclanthology.org/2021.ranlp-1.123), [SINAI OffendES_spans](https://sinai.ujaen.es/en/research/resources/offendesspans-corpus-spanish-offensive-span-identification)
  Support: direct

- **F4 [medium] DETOXIS 2021 / NewsCom-TOX (Spanish) is the closest Spanish option to thread context, but access is unclear.**
  4,359 comments on 21 Spanish news articles about immigration (train 3,463). Labels include toxic (yes/no), toxicity level 0-4 (the closest match to a severity scale in this survey), plus argumentation, stance, target, stereotype, sarcasm, mockery, insult and aggressiveness. The ODESIA portal says "Data access: Public". It is not on HF or Zenodo (none found). The UB repository record is (c) the authors, and no licence is stated. The test size differs between sources (96 vs 891), so check. Whether comments carry parent or reply structure is not verified. The article is context, and the dataset is topic-narrow (immigration).
  Sources: [ODESIA NewsCom-TOX](https://portal.odesia.uned.es/en/dataset/newscom-tox-2021), [DETOXIS overview](https://rua.ua.es/dspace/handle/10045/117492)
  Support: direct for size and labels; interpretation for severity mapping.

- **F5 [medium] HatEval 2019 (es/en tweets) is CC BY-NC 4.0 but needs a request form.**
  About 19,600 tweets (13,000 en, 6,600 es; one source says 6,500 es). Targets are immigrants and women. Labels: HS yes/no, TR (targeted individual vs generic) and AG (aggressive). It is an organiser form, with no HF or Zenodo copy found. Tweets are distributed as text by the organisers, which I believe is correct (low). No thread context.
  Sources: [HatEval page](https://hatespeech.di.unito.it/hateval.html), [SemEval-2019 Task 5](https://aclanthology.org/S19-2007/)
  Support: direct for licence and access (via search snippet, page not opened).

- **F6 [medium] EXIST (sexism, es/en tweets): CC-BY-4.0 on the ODESIA portal for the Spanish 2024 entry, with a register form for memes.**
  About 10k tweets across both languages (train 6,920, dev 1,038, test 2,076 per one paper; ODESIA lists 7,194 and 1,969, a mismatch). Labels: sexist yes/no, intention, and categories, with multiple annotators (learning with disagreements). The EXIST 2024 tweets are the 2023 tweets. No HF or Zenodo copy was found. Identity-group (sexism) only, which overlaps the HateCheck slice, so it is lower priority.
  Sources: [ODESIA EXIST 2024](https://portal.odesia.uned.es/en/node/5559), [EXIST 2024](https://nlp.uned.es/exist2024/)
  Support: direct, with a size contradiction.

- **F7 [medium] ToxiGen is gated, English only and synthetic, so a poor fit.**
  HF `toxigen/toxigen-data`, gated by a sign-up form, about 319k rows, subsets annotated (about 9.9k), annotations (27.5k), train (251k) and prompts (31k). All text is GPT-3-generated and implicit-hate, with no conversation context. The licence was not captured in the extract (I recall it as CC BY-NC-SA / non-commercial; low). Machine-generated text is out of distribution for chat.
  Sources: [HF toxigen-data](https://huggingface.co/datasets/toxigen/toxigen-data)
  Support: direct

- **F8 [medium] The Discord/Twitch-style options are weak.**
  "Hateful Messages" (arXiv 2309.01413): 88,395 annotated Discord messages from adolescents, with a conversational structure, hate-focused. Hosting and licence were not verified, and a Hugging Face copy was not found. Another is holodata/sensai (YouTube live chat of VTubers, labels derived from moderator deletion/ban, so noisy, English/Japanese). Sensai is the closest chat-moderation analogue, but its licence was not read. Please check both before use. Another option is a Twitch LLM-labelled study (arXiv 2605.24000), with no confirmed release.
  Sources: [Hateful Messages](https://arxiv.org/pdf/2309.01413), [HF holodata/sensai](https://huggingface.co/datasets/holodata/sensai)
  Support: direct for existence; licences unverified.

- **F9 [low] From memory, not opened.** Davidson et al. 2017 (en Twitter, 24.8k, hate / offensive / neither, tweet text on GitHub, MIT-style repo licence, labels widely noted as noisy). HateXplain (en, Gab and Twitter, 20k, hate/offensive/normal with rationales, MIT; no parent). Not recommended over CAD and Civil Comments.
  Support: inference

- **F10 [low] Not checked:** IberLEF Spanish Twitter tasks other than those above (e.g. HaHackathon-like, MisoCorpus, HOMO-MEX), and the NewsComm/CONAN counter-speech sets (CONAN has en/fr/it; counter-speech texts are not violations, only the hate side would be useful).

## Recommended shortlist and sampling (pool about 6,000 per language, about 20% target, so about 1,200 candidate positives)
Add roughly 1,200-1,400 candidates per language to about 4,700 Discord messages. The dataset label is only a prior (the judge re-labels), so oversample about 1.2-1.3x so that about 1,000-1,200 are judged violating. These counts are my inference.
- **English (about 1,300):**
  - CAD v1.1: 600 abusive (identity-, affiliation- and person-directed) with parent where `reply_to` exists, plus 100 neutral/counter-speech as hard negatives. This is the thread-context source.
  - Civil Comments: 500, stratified: 250 with toxicity >= 0.5, 100 with severe_toxicity high or threat high (to reach severity 2-3), and 150 with identity_attack. This is the severity anchor.
  - HatEval en (optional, form) or Davidson: about 100. Skip if the form is slow.
- **Spanish (about 1,300):**
  - OffendES: 600 (OFP/OFG, mixed) plus 100 NOE as hard negatives, with the gated terms accepted and recorded.
  - DETOXIS/NewsCom-TOX: 350 comments (toxicity level >= 1, stratified across 1-4, with the article/thread if present).
  - HatEval es + EXIST es: 150 each, only if access is cleared (identity-group, so cap them to avoid overlapping HateCheck).
  - If DETOXIS is unobtainable, take the shortfall from OffendES (up to about 900). Spanish has no verified parent-message set. Context for Spanish will have to come from DETOXIS if it proves to be there.
- Keep only text and an ID; record dataset id, revision/DOI, access date and licence string in provenance. Do not redistribute (OffendES and CAD terms forbid or are unclear on it; HatEval is NC).

## Contradictions
- OffendES licence: sidebar cc-by-nc-sa-4.0 vs text "Apache-2.0" on the same HF page ([SINAI/OffendES](https://huggingface.co/datasets/SINAI/OffendES)); SINAI's own page for the spans variant says do not redistribute.
- EXIST sizes: 6,920/2,076 (paper) vs 7,194/1,969 (ODESIA). DETOXIS test: 96 (ODESIA) vs 891 (AI-UPV paper). HatEval es: 6,600 vs 6,500.

## Missing evidence
- CAD's formal Zenodo licence field, and CAD's exact label counts (the Zenodo fetch timed out).
- Whether DETOXIS records parent/reply structure, and DETOXIS's real licence/download route.
- Licences of ToxiGen, Hateful Messages and Sensai; Davidson and HateXplain details (not opened).
- Last-update dates for most sets (Civil Comments page shows none).
- Whether HatEval/EXIST allow use by those who have not filled in the form (must fill it).

## Sources
- Kept: HF google/civil_comments (https://huggingface.co/datasets/google/civil_comments): primary, licence and schema.
- Kept: HF SINAI/OffendES (https://huggingface.co/datasets/SINAI/OffendES): primary, gating and labels.
- Kept: Zenodo 4881008 (https://zenodo.org/records/4881008, via search snippet): CAD primary record.
- Kept: HatEval page (https://hatespeech.di.unito.it/hateval.html), ODESIA portal pages, HF toxigen-data, NAACL CAD paper.
- Rejected: HF mteb/CAD: HTTP 401, not opened.

## Not covered
- Check against the code: how the pipeline stores a missing parent, whether the severity 0-3 mapping can consume Civil Comments scores, and whether the 4,700 base count stays at 50k Discord messages sampled down.
- Hugging Face revision hashes to pin (not captured); IberLEF datasets other than those named; Spanish thread-structured sets from Reddit.

## Open questions
- [unverified] CAD Zenodo licence name; DETOXIS licence and thread structure; Sensai and Hateful Messages licences.
- [decision] Whether to accept CC BY-NC-SA / NC data (OffendES, HatEval) for a research-only classifier, given the project does not redistribute data.
- [approval] Not taken: HatEval request form at https://hatespeech.di.unito.it/hateval.html and OffendES HF gate acceptance, which need a human to submit contact details.
