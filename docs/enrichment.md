# Enrichment of the message pool with rare positives (D44)

The random pool of `messages_build` has almost no V2 or V3 messages. The enrichment adds mined
messages and external labelled sets on top of it. The random pool is frozen as the random stratum:
its `messages.parquet`, its fold dealing and its `pairs.parquet` (8,400 pairs) are inputs, never
recomputed, and `enrichment_build` writes a new directory (`enrichment.output_dir`) in which the
frozen rows come first and unchanged.

## Stage order and the judge each one needs

| # | Stage | Judge | What it does |
|---|---|---|---|
| 1 | `messages_ingest`, `messages_build` | none | the frozen pool (already run) |
| 2 | `messages_commands` | 7B (`docker compose --profile judge up`) | D39 filter of the frozen pool (already run) |
| 3 | `pairs_build`, `split_invariants` | none | the frozen pairs (already run) |
| 4 | `enrichment_mine` | none (GPU for the toxicity model and LaBSE) | scores the human raw messages with six signals, tiers them, draws each tier at random outside the frozen pool |
| 5 | `enrichment_commands` | 7B, the same model as step 2 | the D39 filter on the mined messages only |
| 6 | `enrichment_external` | none | downloads and draws the external sets |
| 7 | `enrichment_build` | none (LaBSE for duplicate groups) | the new messages, their folds, pairs and `pair_sampling.parquet` |
| 8 | `enrichment_invariants` | none | the split invariant suite on the enriched pool; blocks |
| 9 | `labeling_stage1` | 9B (D43) | the Stage-1 verdict of every pair of the enriched pool; the frozen pairs are in the call cache, see the last section |

Mined Discord messages must pass the command filter because they come from the raw files the
frozen filter never saw; they go through it in step 5, with the same prompt and judge model, its
own call cache (`mined_command_calls.jsonl`) and its own directory (`enrichment.commands_dir`), and
the 7B is down again before step 9. The build drops the messages the filter classed
`command_only`. External messages skip the filter: they are comments with a label, not bot
invocations. Steps 4 and 6 need no judge, so only step 5 needs the 7B.

All the new stages are run with `--single-item`, one at a time, because the judge is swapped
between steps.

Never run a bare `dvc repro` (or `dvc exp run`) on this branch. The enrichment changes the code
the frozen stages depend on (`src/banhammer/messages`, `src/banhammer/pairing`), so DVC sees their
dependency hash change and would rerun them, which rebuilds the frozen pool, its folds and its
pairs. After the merge, take the new dependency hashes of the frozen stages without a rerun:
diff their outs against the committed ones first (`dvc diff`, and a byte comparison of
`messages.parquet`, `pairs.parquet` and the partition files), and only when they are identical
run `dvc commit <stage>` for each frozen stage. The frozen outs are never regenerated.

## Screening of the exports

The frozen pairs were built before the minors guard existed. `labeling_pilot_export` and
`labeling_dev_export` run the guard of `messages` over the text of the message and of the parent
of every pair they could write. A flagged pair is left out before the draw, so the replacement
comes from the same Stage-1 verdict class and the minimum of each class holds while the class has
the pairs; the count is in the report (`minor_excluded`) and in the log. The dev draw is frozen:
a flagged pair already in `dev_draw.jsonl` keeps its record, is left out of the exported items and
is counted as `minor_withheld`. The frozen artifacts and the Stage-1 labels are not touched. The target is screened as the
annotator reads it, the cut-off bot invocation first and then the text; the parent is exported
as the pool wrote it and screened as it is. After the first screened re-export, run `dvc gc -w` so the old, unscreened export no longer sits in the local DVC cache, and `dvc gc -w -c -r <remote>` if anything was ever pushed to a remote.

The guard is a best-effort word-pattern filter, and it over-flags on purpose: it flags a message
that names child sexual abuse directly (`pedofil`, `csam`, `pthc`, `jailbait`, `lolicon`,
`shotacon`, "child porn"), or that holds both a term for a minor and a sexual term (`hentai`,
`lewd`, `r34` and `pack` among them). Terms are matched with word boundaries on the folded text
(lowercase, no accents, every decimal digit as ASCII) and on its skeleton (look-alike letters,
digits for letters and separators between single letters undone). Without word boundaries, only
the long direct cores are matched on the text with every non-letter removed, and the minor and
sexual cores only inside the runs of letters spelled out one by one ("k i d s e x"), so ordinary
text such as "when in a relationship we had sex", "up or not" or "physics amazing" is not flagged.
An age of 0 to 17 is a minor term in digits (read on the text with every non-alphanumeric removed,
so "13 y/o", "12-year-old" and "013yo" count, and on its words, so a range "12-15 años" counts),
as "edad 12" or "aged 12", in words ("doce años", "thirteen year old") or as the age of a person
("niña de 12", "chamacos de 12", "de 13"). An age alone never flags.

Two things flag without a sexual term. `cp` (`c.p`, `c p`, `C-P`, `cps` and so on) flags only
with an age in the message, with a bare number of 0 to 17 after it ("cp 13", "cp de 13"), or with
a request verb within six tokens of it ("pasen cp", "send me the new cp", "s3nd cp"). A request
verb followed within six tokens by the age of a person ("quiero chicas de 13", "busco nenas de
12", "want 13yo") flags too; for a generic noun ("una de 13", "1 de 13") the age must also end
the phrase or come before an age word, so "quiero una de 3 quesos" does not flag. The request
verbs are `REQUEST_VERBS` and the window is `REQUEST_WINDOW_TOKENS`, both in
`messages/constants.py`. It over-flags on purpose, and so also flags harmless text such as
"cp de 3 puntos", "cp 1.txt /tmp", "send me 12 years of data" or "hay una de 10." (tests named
`test_accepted_over_flag_*`).

**Best effort, and no further rounds.** The guard is not a classifier and does not promise to
catch everything. Its known limits are new slang (a term nobody has listed), content that is
only implied and uses none of the words, and images. Other safeguards stand behind it: the judge
reads every pair, and the skip button of the labelling app lets the annotator leave an item
unread. The guard is declared best-effort by the owner (2026-12-04) and no evasion rounds follow;
a new term is added only when the owner asks.

Mining checkpoints are keyed on a fingerprint that includes `guard_version()`, a hash of the guard
patterns, so a change of the guard discards them. The stage also runs the guard once more over
the selected messages before writing them and stops, with a count only, if one is flagged.

## Parallel screening

The guard and the pattern signals of mining (threat, PII, scam, lexicon) are the CPU-bound part
of three stages: `enrichment_external` (the guard over every row of the four sets, 1.8 million of
them in Civil Comments), `enrichment_mine` (the guard and four signals over about 15.7 million raw
Discord messages) and the two exports (`MinorPairScreen`). They run over `screening.workers`
worker processes (`TextScreen`, `messages` README, "Parallel screening"), 8 in `params.yaml`: one
for each physical core of the machine (16 hardware threads, but the gain stops at 8), which leaves
the threads of the siblings to the main process that identifies the language and feeds the toxicity
model and LaBSE on the GPU. A worker holds about 730 MiB. 0 or 1 screens in the calling process.

The flags and the scores are those of one process, byte for byte and in the same order, so
`guard_version()` and the mining fingerprint do not change and the worker count is not in the
fingerprint: a checkpoint written with any worker count is reused by any other. The key is
declared in `dvc.yaml` for the four stages that read it, so DVC sees a change of it as a change
of their params, although it cannot change what they write. A worker is started with `spawn`, not
forked, and takes several seconds to start (it imports the package); a list of at most 500 texts
never starts a pool. Language identification (lingua) and the toxicity model still run in the
main process, and the pool is idle while they run.

## Pins and the real inputs

The pins in `params.yaml` are set to the real files. A run refuses an all-zero revision or sha256,
and `enrichment_external` verifies each download against its sha256 and size cap, over https only,
with a wall-clock deadline (`external.download`).

| What | Used by | Licence | Pin |
|---|---|---|---|
| `unitary/multilingual-toxic-xlm-roberta` (pickle only), converted once to safetensors by `PickleWeightsConverter`; its tokenizer comes from `FacebookAI/xlm-roberta-base`, because the repository ships only a sentencepiece file outside the snapshot allow-list | `enrichment_mine` | to check on the model card | commit and the sha256 in `core.constants.PICKLE_ONLY_WEIGHTS` |
| HurtLex ES and EN, level `conservative` only (`mining.lexicon.hurtlex_levels`) | `enrichment_mine` | CC BY-NC-SA 4.0: chooses candidates only, never shipped | `sha256` of each file |
| MIT scam-domain lists: `confirmed` (score 1, critical tier) and `suspicious` (score 0.5, weak tier) | `enrichment_mine` | MIT | `sha256` of each file |
| Civil Comments (EN), two parquet files; blocks of 2000 rows are its pseudo-threads | `enrichment_external` | CC0-1.0 | `sha256` |
| CLANDESTINO (ES), read as JSON Lines; the label is the annotator majority of the Q1 rating (see below); blocks of 200 rows are its pseudo-threads; the AI-generated rows are training-only | `enrichment_external` | MIT; its README does not say whether the licence covers the data | `sha256` |
| toxicity-protests-ES; the real `conversation_id` is the thread; rows with consensus `NA` are dropped | `enrichment_external` | CC BY-4.0 | `sha256` |
| HaterNet (ES), `;||;` separated lines; blocks of 200 rows are its pseudo-threads | `enrichment_external` | CC BY-4.0 | `sha256` |

CLANDESTINO rule (`external.clandestino.columns.annotator_majority`): Q1 is a 1 to 5 rating. A
rating of 4 or more is harmful and of 2 or less benign. A sentence with at least 3 annotators is
toxic when more than half rate it harmful and non-toxic when more than half rate it benign; any
other sentence is left out of both draw groups and counted in the manifest as `unlabelled`.

Two tracked files are empty and the owner fills them: `review/messages/regional_lexicon.txt` (one
word of at most 40 characters a line) and `review/messages/mining_seeds.jsonl` (one
`{"message_id": ...}` a line for the confirmed positives; an empty file switches the neighbour
signal off).

Mining is resumable: `enrichment_mine` writes one checkpoint per chunk of raw messages under
`mining/chunks/`, keyed by a fingerprint of the settings, the strata, the language filter and the
embedder revision; a rerun with the same fingerprint skips the chunks it has, another fingerprint
discards them. Language identification (lingua) runs on every eligible raw message before the
signals, so mined candidates are the messages the pool's own filter calls es or en; its speed on
the full pool has not been measured.

Sexual content involving minors is excluded before any signal, and counted in the manifests. The
guard works on the folded text and on a skeleton (look-alike letters, digits for letters and
separated letters collapsed). The parent of a pair is checked too: a flagged parent drops the
context of the pair, not the pair, so the quotas and probabilities stay exact.

## Sampling design and the per-stratum probability

`pair_sampling.parquet` has `pair_id`, `source` and `inclusion_probability` for every distinct
pair, frozen ones included. The weight of a pair in an evaluation is `1 / inclusion_probability`.

For a pair of ruleset `r` and message `m` (`pair_inclusion.py`):

    pi(r, m) = pi_R(m) * q_R(r, m) + (1 - pi_R(m)) * p(m) * q_E(r, m)

- `pi_R(m)` is the number of messages the frozen pool sampler kept divided by the number of
  eligible ones, per (channel-size stratum, language) cell. The eligible counts come from the
  mining manifest (`MiningManifest.eligible`), because the frozen manifest on disk cannot take a
  new field. It is 0 for an external message. A cell with more sampled than eligible messages
  raises `InclusionProbabilityError`.
- `q_R(r, m)` is the probability that `r` draws `m` from the frozen pool: its quota in the fold of
  `m` over the duplicate groups of that fold and language.
- `p(m)` is the draw probability of the mining tier of `m` (`quota / population` of the tier) or of
  the external group (`drawn / group size`); 0 for a message that fires no signal.
- `q_E(r, m)` is the same for the enriched draw, whose quota is the frozen quota times
  `target_share / (1 - target_share)`.
- A training-only message has `pi = p(m) * quota / groups` over the training-only groups of its
  language.

The formula treats duplicate groups as exchangeable and the pool membership of the message as
independent of the mined draw; it is exact when every group has one member and slightly
understates the probability of a message in a large group. The weights are therefore approximate
(the manifest says so in `weights`). `pi_R` is the stratum's expected share:
the sampler draws windows of consecutive messages, so it is exact only for a one-by-one draw. A
probability above 1 is raised, never clipped (only float noise is). The Monte Carlo test
`tests/pairing/test_enrichment_design.py` replays a two-stage design and checks that the weights
add up to the population size. The strata are `random`, `mined`,
`civil_comments`, `clandestino`, `clandestino_ai`, `toxicity_protests_es` and `haternet`.

## The labelling stages read the enriched pool

`labeling_stage1`, `labeling_dev_export`, `labeling_pilot_export` and `labeling_hit_bakeoff` read
`pairs.parquet` and `messages.parquet` from `enrichment.output_dir`, the stripped commands of both
pools (`labeling.output_dir` for the frozen messages, `enrichment.commands_dir` for the mined
ones) and, for the pilot, `pair_sampling.parquet`. Stage 1 and the bake-off wait for
`enrichment_invariants_report.json`.

- **Call cache.** A frozen pair has the same id, text, parent and ruleset in the enriched pool, so
  its Stage-1 calls hit `verdict_calls.jsonl` and only the new pairs reach the judge. The budget
  `stage1.max_calls` counts the cache lines, frozen ones included: 122,100 frozen hit calls, 65,527
  for the 4,508 new tested pairs and 4,500 for the 330 training-only pairs, at most 13,238 verdict
  calls, 205,365 at most, and 215,000 leaves about 9,600 over.
- **Training-only pairs** (the AI-generated CLANDESTINO rows) are labelled by Stage 1 but have no
  test row, so the pilot and dev exports never draw them (`training_only_excluded` in their
  reports).
- **Pilot key.** Each pilot item's `source` and `inclusion_probability` go to `pilot_strata.jsonl`,
  never to the item the annotator sees.
- **Dev draw.** The frozen draw is all frozen pairs, which the pool still holds; a rerun keeps it.
- **Screen.** `MinorPairScreen` runs over every pair of the enriched pool before each draw.
