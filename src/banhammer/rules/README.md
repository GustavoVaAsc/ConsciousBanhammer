# rules

`rules` is the S1 step of the project: it turns the community rules that curators write by hand
into a corpus of atomic rule items, finds the items that say the same thing, and groups them
into canonical clusters. A cluster is one rule as seen across communities and languages. The
pipeline uses the clusters to build the rule-conditioned data (proposal 4.1, D15).

The package sits in the pipeline layer. It imports only `core` and `embeddings`, which the
import-linter contract in `pyproject.toml` enforces; [labeling](../labeling/README.md) imports
`rules` for the presort of the queue, not the other way round. The DVC entry points that run it live in
[stages](../stages/README.md).

The YAML format of a ruleset is in [docs/rules.md](../../../docs/rules.md). This README covers
the code and the review loop.

## Contents

- [Data flow](#data-flow)
- [Modules](#modules)
- [Configuration](#configuration)
- [Review loop](#review-loop)
- [Design notes](#design-notes)
- [Running the tests](#running-the-tests)
- [Privacy and safety notes](#privacy-and-safety-notes)
- [See also](#see-also)

## Data flow

Curators write the rulesets. The three stage classes run in order, and two human queues sit
between them.

```mermaid
flowchart LR
    yaml["rulesets/*.yaml<br/>one file per community"] --> atomize["AtomizeStage<br/>validate, write records"]
    atomize --> rules["rules.parquet<br/>rulesets.parquet"]
    rules --> candidates["CandidateStage<br/>LaBSE neighbours, NLI both ways"]
    candidates --> pairs["candidate_pairs.parquet"]
    candidates --> q1["entailment_review_queue.jsonl"]
    q1 --> d1["entailment_decisions.jsonl<br/>(human)"]
    d1 --> canon["CanonicalizeStage<br/>union-find, diameter check"]
    pairs --> canon
    rules --> canon
    canon --> clusters["canonical_clusters.parquet<br/>saturation_curve.parquet"]
    canon --> q2["split_review_queue.jsonl"]
    q2 --> d2["split_decisions.jsonl<br/>(human)"]
    d2 --> canon
    q1 -.-> presort["rules_presort (labeling)<br/>judge P(same), both orders"]
    presort -.-> q1s["entailment_sorted_review_queue.jsonl<br/>(open this one)"]
```

`rules_presort` is optional and lives in [labeling](../labeling/README.md#the-entailment-presort):
it only sorts and annotates the queue, and `CanonicalizeStage` does not read its output.

Each stage class takes its collaborators in the constructor. `CanonicalizeStage` receives a
`RulesStore`, a `Canonicalizer` and the `ReviewFiles`, so tests replace the store and the files
(H3).

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `loader.py` | `RuleCorpusLoader` | Reads and validates every ruleset file, and reports each problem with its file name. Uses a safe YAML loader that refuses anchors, aliases and merge keys, files over `MAX_RULESET_FILE_BYTES` (1 MiB) and documents nested too deeply, and never repeats more than 40 characters of the input in a message. |
| `records.py`, `schemas.py` | `RuleRecord`, `Ruleset`, `RuleType`, `RulesSchema`, `RulesetsSchema` | The record of one rule, the ruleset record (with its optional `sanctions` ladder, D41, whose schema is `banhammer.core.sanctions`), and the pandera schemas of the two Parquet files. The ladder is input of the policy engine and is not in `rulesets.parquet`. |
| `corpus.py`, `frames.py` | `RuleCorpus` | The validated rules as one table, with the text that is embedded (`statement_texts`) and the text that is entailed (`item_texts`) for each item. |
| `atomize_stage.py` | `AtomizeStage`, `AtomizeSettings` | Stage class of `rules_atomize`: loads the corpus and writes the two Parquet files. |
| `candidates.py` | `CandidateGenerator` | Chooses the candidate pairs: the nearest items of other rulesets, above the cosine floor. |
| `entailment.py`, `cross_encoder_entailment_scorer.py` | `EntailmentScorer`, `CrossEncoderEntailmentScorer`, `ScoredPair`, `PairOutcome` | Scores entailment in both directions with the NLI model and sorts each pair into edge, no edge or review. |
| `candidate_stage.py` | `CandidateStage`, `CandidateSettings`, `NliSettings` | Stage class of `rules_candidates`. |
| `review.py` | `ReviewFiles`, `ReviewQueueBuilder`, `ReviewDecisions`, `EntailmentReviewItem`, `SplitReviewItem` | Reads and writes the JSON Lines queues and decision files (`read_entailment_queue` is what the presort reads), and checks the decisions against the queues. |
| `canonicalizer.py` | `Canonicalizer`, `Cluster`, `ClusterResolution`, `CanonicalizationResult` | Builds the clusters with a union-find over the accepted edges, checks each diameter, and applies the split decisions. |
| `saturation.py` | `SaturationCurveBuilder`, `SaturationPoint` | Adds rulesets in harvest order and records how many new clusters each step adds. |
| `canonicalize_stage.py` | `CanonicalizeStage`, `CanonicalizeSettings` | Stage class of `rules_canonicalize`. |
| `store.py` | `RulesStore` | Writes the stage outputs atomically, and removes an earlier run's clusters and curve first. |
| `settings.py` | `RulesSettings`, `AtomizeSettings`, `CandidateSettings`, `CanonicalizeSettings`, `NliSettings`, `RulesReviewSettings` | The `rules` section of `params.yaml`, validated per stage; `RulesReviewSettings` is the two directories `rules_presort` reads. |
| `constants.py` | `RULES_SECTION`, the file names, `Language` (re-exported from core) | Fixed facts: file names and the section name. |
| `errors.py` | `RulesError`, `RuleCorpusError`, `RulesetFormatError`, `ReviewPendingError`, `ReviewDecisionError`, `ReviewFileError`, `EntailmentError`, `CanonicalizationError` and others | Specific exceptions, each deriving from `banhammer.core.errors.BanhammerError`. |

`rules/__init__.py` re-exports the public names. `CrossEncoderEntailmentScorer` loads on first
access, so importing the package does not import `sentence_transformers`.

## Configuration

Every key is in the `rules:` section of `params.yaml`. Each stage declares only the keys it
reads (see the table in [stages](../stages/README.md#stages)).

| Key | Used by | Meaning |
|---|---|---|
| `rules.rulesets_dir` | `rules_atomize` | Directory of the curated YAML files (`rulesets/`). |
| `rules.output_dir` | all three | Directory of the Parquet outputs (`data/rules/processed`). |
| `rules.review_dir` | `rules_candidates`, `rules_canonicalize` | Directory of the review queues and decisions (`review/rules/`). |
| `rules.neighbours_k`, `rules.neighbours_chunk_size`, `rules.neighbours_min_cosine` | `rules_candidates` | Candidates per item, search chunk size, cosine floor. |
| `rules.entail_high`, `rules.entail_low` | `rules_candidates` | Edge at or above `entail_high` in both directions; no edge at or below `entail_low`; review otherwise. |
| `rules.nli.model`, `rules.nli.revision`, `rules.nli.batch_size`, `rules.nli.max_length` | `rules_candidates` | The NLI model, pinned to a commit. |
| `rules.diameter_max` | `rules_canonicalize` | Largest cluster diameter accepted without review. |
| `rules.saturation_step` | `rules_canonicalize` | Rulesets per row of the saturation curve. |

The thresholds (`neighbours_min_cosine`, `entail_high`, `entail_low`, `diameter_max`) are
provisional. They need calibration on a labelled sample of candidate pairs before the first full
run (see [docs/rules.md](../../../docs/rules.md#the-nli-model)).

## Review loop

Two queues need a person. Nothing is accepted until a person answers it.

1. `rules_candidates` writes `entailment_review_queue.jsonl`. It holds every pair where the NLI
   scores of the two directions fall between the two thresholds and that has no decision yet in
   `entailment_decisions.jsonl`, so a pair is never reviewed twice. It reads that file and
   declares it in `deps`; it never changes it.
   Optionally, `rules_presort` (in `labeling`, with the local judge) writes
   `entailment_sorted_review_queue.jsonl`: the same pairs, the likeliest "same norm" first, each
   with the judge's `p_same`. It ranks and annotates only; it decides nothing and drops nothing.
2. A reviewer (opening the sorted queue when there is one) writes one line per pair into `review/rules/entailment_decisions.jsonl`, with
   `"accept": true` for an edge. The Gradio app of `annotation/` (D23) is planned for this, and
   the file format is the contract.
3. `rules_canonicalize` reads the decisions and builds the clusters. It writes
   `split_review_queue.jsonl` for every cluster over `diameter_max`.
4. The reviewer writes `review/rules/split_decisions.jsonl`. Each decision either keeps a cluster
   whole or splits it.
5. `rules_canonicalize` fails with `ReviewPendingError` while any answer is missing. It writes the
   clusters only after every answer is in.

The decision file is the human record and is never trimmed. An **accepted**
entailment decision always adds a merge edge, whatever the pair's candidate outcome (not a
candidate, review, edge or no-edge): it is a human fact (D14, 2026-12-03) and the model never
overrides it. It may merge two rules of the same ruleset; the diameter check and the split review
still apply. `rules_canonicalize` logs at INFO the count applied for pairs that are not queued or
an edge. A **rejected** decision answers a review pair, and is ignored for a pair outside the
candidates or that is now an edge or no-edge outcome; those are counted in one warning, stay in
the file and apply again if the pair is queued. A malformed line, two decisions for the same item,
an entailment decision that names a rule id missing from the corpus and a split decision for a
cluster that was not flagged are errors. A change to the entailment answers can invalidate split
decisions made earlier, and the code rejects those split decisions.

The formats of the queues and decisions, with examples, are in
[docs/rules.md](../../../docs/rules.md#review-files).

## Design notes

- **Atomic items.** A sentence with several prohibitions is several records. The code never
  splits rules automatically (docs/rules.md).
- **Same-ruleset pairs are never candidates.** Candidates come from other rulesets only, so
  items of one community do not use up the `k` places (`candidates.py`).
- **Both directions.** A pair is an edge only when both entailment probabilities reach the high
  threshold. One direction is not enough, because the NLI model scores "No insults." against
  "No insults toward streamers." low in one direction and high in the other (docs/rules.md).
- **Clusters as union-find.** `UnionFind` from `core` merges the accepted edges. The cluster id
  is `c-` plus the smallest rule id, so it does not depend on the order of the edges.
- **Outputs are written atomically.** Each file goes to a temporary file in its directory and is
  moved into place, so an interrupted run never leaves a half-written artifact (`core`'s
  `atomic_destination`).

## Running the tests

| Machine | Command |
|---|---|
| Any machine, no GPU, no network | `uv run pytest -m "not gpu and not integration" tests/rules` |
| GPU box, inside the `work` container | `docker compose --profile train run --rm work uv run pytest -m "not integration" tests/rules` |
| Real NLI and LaBSE models (only when asked) | `uv run pytest -m integration tests/rules` |

`tests/rules/test_entailment_integration.py` and `tests/rules/test_pipeline_integration.py` use
the real models and are marked `integration`. The unit tests use doubles
(`tests/entailment_double.py`, `tests/embedder_double.py`) and make no network calls.

## Privacy and safety notes

- **Public text only.** The rulesets hold rule text from public rule pages. Each file records
  `source_url`, `harvest_date` and `terms_note` (proposal 4.6, H14). Do not add user names,
  message text or personal data to a ruleset.
- **Logs carry counts and ids.** The stages log the number of items and the ids of rules, never
  the rule text.
- **Model loads are pinned and offline.** The NLI model and LaBSE load through `core`'s
  `download_snapshot` at a commit hash, and from the local snapshot without remote code.
- **Parquet boundaries are checked.** `RulesSchema` and `CanonicalClustersSchema` validate the
  two boundary artifacts, and the stages fail on a schema violation (D28).

## See also

- [docs/rules.md](../../../docs/rules.md): the ruleset YAML format, the review formats and the NLI model.
- [stages](../stages/README.md): the DVC stages, their inputs and outputs, and the commands.
- [labeling](../labeling/README.md#the-entailment-presort): `rules_presort`, the judge's pre-sorting of the entailment queue.
- [embeddings](../embeddings/README.md): LaBSE and the exact neighbour search used for candidates.
- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D14 (LaBSE for rule candidates), D15 (rule graph edges), D28 (data contracts).
