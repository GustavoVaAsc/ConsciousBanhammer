# Enrichment of the message pool with rare positives

Status: decided 2026-12-04 (rounds 1 and 2), recorded as D44 in `docs/reviews/architecture/doc.md`.

## Changes in round 1

## Changes in round 2

- `spanish-set`: CLANDESTINO, toxicity-protests-ES, and HaterNet if its file holds tweet text (section 2).
- `clandestino-licence`: MIT is accepted as covering the repository's data, and the gap is recorded in the provenance manifest (section 2).
- `overall`: answered in chat (the number of labelling rounds and the tool).


- `mining-signals`: all six signals are adopted (section 1).
- `nc-for-sampling`: NC lexicons such as HurtLex may choose which messages are labelled, and are never redistributed or shipped (section 1).
- `external-sets`: Civil Comments only for English. CAD, OffendES, DETOXIS and HatEval are dropped. The owner asked for an open Spanish set; a search is running (section 2, open question `spanish-set`).
- `stage2-api-for-nc`: answered "Nope, let's change direction here". Read together with `external-sets` as: **no non-commercial or research-only labelled set enters the pool at all**, so only openly licensed data is added, and all of it may go to the Stage-2 API. The question is removed. If that reading is wrong, comment on this line.
- `external-in-eval`: training and evaluation, with a slice per source (section 3).
- `target-share`: about 35% (section 4).
- `v3-evaluation`: the gate runs on V0, V1 and V2-or-higher; V3 is reported alone with its interval (section 5).
- `anything-else`: nothing to add.

## The decision needed

The Discord pool is almost all clean. In the owner's 50 random dev items, 4 are V1 (about 8%, 95% interval about 2% to 19%) and none is V2 or V3. In the 600-pair trial, the judge found 3 V2 and no V3, and its V1s were mostly wrong.

Training a four-class ordinal model, and the calibration gate (kappa at least 0.70 overall and at least 0.60 per class on 800 items), both need hundreds of V2 and some V3. At the rates above, the 8,400 pairs hold perhaps a few dozen V2 and close to no V3.

The owner chose to **mine the raw Discord download for positives and add external labelled sets**. This document settles how: which signals, which datasets, how the new messages enter the pool and the five folds (D42), and how evaluation stays honest when positives are oversampled.

Sources: `docs/research/mining-rare-positives-es-en.md` (2026-12-04) and `docs/research/dataset-terms.md` (2026-12-02). Finding ids below refer to the first file as M-F*n* and to the second as T-F*n*.

## 1. Mining the raw Discord download

About 15 GB of raw Discord Unveiled messages are already on disk (`data/messages/raw`). The 50,042-message pool is a small sample of it, so the raw files hold far more positives than the pool, in the same domain.

Proposed candidate signals, each run over the raw messages of the servers already selected:

| Signal | Finds | Source and licence |
|---|---|---|
| Toxicity score | insults, harassment, hate | Detoxify multilingual or `unitary/multilingual-toxic-xlm-roberta` (Apache-2.0, ES and EN), M-F6. The textdetox classifiers (OpenRAIL++) as a second opinion |
| Lexicon match | slurs and insults | HurtLex ES and EN (CC BY-NC-SA 4.0), M-F1. Used only to sample, never shipped. No open Mexican or Rioplatense lexicon exists (M-F3), so we add a short owner-written list of regional terms |
| Threat patterns | threats | Hand-written syntactic patterns (EN and ES: "te voy a", "I will find you", ...) expanded with LaBSE neighbours, M-F3 |
| PII shapes | doxxing | `python-phonenumbers` (Apache-2.0) for MX, ES and AR phone shapes, plus email and street-address patterns, M-F5 |
| Scam domains | scam and phishing, bot spam | The MIT-licensed scam-domain lists (nikolaischunk, daltonmenezes), M-F4, plus lookalike checks for "discord", "steam" and "nitro" |
| LaBSE neighbours | anything like a confirmed positive | The project's own embedder (D13 to D15): nearest neighbours of the owner-confirmed positives |

Every candidate then goes through the fixed judge (task #52), and a sample goes to the owner.

**Decided:** all six signals. V3 needs the last four, because the toxicity models do not look for threats, doxxing or scams (M-F6).

**Decided:** a non-commercial resource such as HurtLex may choose which messages a human labels. It is never redistributed and never part of a released artefact.

## 2. External labelled sets

**Decided:** only openly licensed labelled data enters the pool. No non-commercial or research-only set is used, so every external message may go to the Stage-2 API like the rest.

| Set | Language | Licence and access | Status |
|---|---|---|---|
| Civil Comments | EN | CC0, open (T-F2) | Adopted; sampled, news comments with graded toxicity |
| CLANDESTINO, toxicity-protests-ES, HaterNet (if text) | ES | MIT, CC BY 4.0, CC BY 4.0 | Adopted; see the Spanish candidates below |
| CAD | EN | CC BY 4.0, open | Not selected |
| OffendES, DETOXIS, HatEval | ES (and EN) | NC, research only or gated | Dropped |

Their labels are not our verdicts. Each external message is paired with our rulesets like any pool message and labelled by our judge and the owner under the Verdict Standard. The source label only helps us choose candidates.

### Spanish candidates (open licence, no gated request)

From `docs/research/spanish-open-toxicity-datasets.md` (S-F*n*), with two facts checked by hand on 2026-12-04: the CLANDESTINO repository's licence (GitHub API: MIT, archived) and its data file size (104 MB).

| Set | Licence and access | Content | Context | Remarks |
|---|---|---|---|---|
| CLANDESTINO (Microsoft) | MIT on the repository, open download; the README does not say whether MIT covers the data (S-F1) | Spanish toxic language from 7 countries with locale tags; hate, microaggressions, self-harm, disinformation and more, with target groups; a mix of human-written and AI-generated text, labelled as such | None | The repository is archived (June 2026), so the data is frozen |
| HaterNet | CC BY 4.0, Zenodo, open (S-F2) | 6,000 Spain tweets from 2017, hate or not | None | Not yet known whether the file holds tweet text or only ids; ids would need hydration under the X terms |
| toxicity-protests-ES | CC BY 4.0, Hugging Face, open (S-F5) | 1,000 Argentine tweets (August 2020), toxicity and insult, two coders | Reply and conversation ids; parent text not confirmed | Small; the card says it is still in progress |
| HateCheck-ES | CC BY 4.0, open (S-F3) | 3,750 template-made test cases | None | A functional test suite; evaluation only, not natural messages |

The textdetox Spanish split comes from CLANDESTINO under openrail++, which is not a plain permissive licence, so it is not needed: CLANDESTINO is taken from its own repository (S-F4). Sets with no licence (piuba-bigdata contextualized hate speech, dolfsai/toxic_es) are excluded.

**Decided:** CLANDESTINO, with its AI-generated rows used for training only and only its human-written rows in evaluation; toxicity-protests-ES for Rioplatense coverage; HaterNet only if its file holds the tweet text (if it holds only ids, it is dropped rather than hydrated). HateCheck-ES is not added.

**Decided:** CLANDESTINO's MIT licence is taken as covering the data in the repository. The provenance manifest records that the README does not say so explicitly.

## 3. How new messages enter the pool and the folds

- **Mined Discord messages** come from servers and channels that are already in the pool. They join the pool with a new `stratum` value (for example `mined`), are paired with the rulesets of their own fold by the same channel dealing as D42, and so cannot leak across folds.
- **External messages** have no Discord channel. Each external set (or each thread, where the set has threads, as CAD does) is treated as one channel for the D42 dealing, so a thread never spans two folds.
- **Pairing:** a mined or external message is paired with the rulesets the pairing stage already gives a message of its language and fold. No new ruleset is added.

**Decided:** external messages count in training and evaluation, with a slice per source, so the report shows whether a gain comes from Discord or from the external data.

## 4. Honest evaluation under oversampling

Mining picks messages that are far likelier to be positive than a random one. Metrics computed naively on the mixed pool overstate precision and understate how rare violations are.

The fix is to record, for every message, the probability that it entered the sample, and to weight the evaluation by its inverse (importance weighting, M-F9: Sawade 2010, the PURE estimator of Farquhar 2021). The pool keeps a random stratum, which is today's uniform sample, so the weights are known and the miss rate of the filters can be estimated.

**Decided:** about 35% of the pairs are mined or external positive candidates; the rest stays the random stratum that carries the weights.

## 5. V3

V3 on a first offence is only the fixed list (doxxing, a credible threat, sexual content involving minors, spam or scam from an evident bot account) or a rule that says so. Even with mining, V3 will stay at a few dozen items.

- Sexual content involving minors is **not** mined. The pool never seeks it out, and the owner is never shown it on purpose. If it turns up it is excluded from the pool and not labelled.
- Doxxing, threats and bot scams are mined by the PII, threat and scam-domain signals above.

**Decided:** the calibration gate runs on V0, V1 and V2-or-higher (V2 and V3 merged), since both are the verdicts the engine sanctions (D31). V3 is reported alone with its wide interval.

## 6. Order of work

1. The judge bake-off (task #52) picks the judge. Mining is only as good as the judge that sorts the candidates.
2. The prefix strip (task #53) lands, because it changes message text and therefore the call cache keys.
3. The mining stage and the external-set adapters are built (one coder, with review and audit: new data sources and PII patterns).
4. The pool, pairs and folds are rebuilt, the full Stage-1 run follows, then the 200-item pilot export.

