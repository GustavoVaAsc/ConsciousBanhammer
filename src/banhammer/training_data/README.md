# training_data

`training_data` is the step between the labels and the training of the classifier. It joins the pairs
with their folds (S3, enriched by D44), the sampling design, the Step-B labels (S4) and the owner's
labels into the `TrainingData` files that `banhammer.models.fold_main` reads from `training.data_dir`:
`training_examples.jsonl` and `training_rulesets.jsonl`. It trains nothing and labels nothing.

The package imports `core`, `models` (the `TrainingData` contract, which it does not change), `rules`,
and, through their public exports, `pairing`, `labeling` and `messages`. It sits above the pipeline
subpackages and below `stages`: the import-linter contract lets only `stages` import it. The DVC stage `training_data_build` is wired in
[`stages/training_data_build.py`](../stages/training_data_build.py).

## Data flow

```mermaid
flowchart TD
    pairs["pairs.parquet<br/>one row per pair and fold: role, ruleset_heldout, parent"] --> builder
    sampling["pair_sampling.parquet<br/>source, inclusion_probability (D44)"] --> builder
    texts["messages.parquet + command_texts.parquet<br/>text of each message, bot invocation cut off (D39)"] --> builder
    parts["message_partitions.parquet<br/>channel of each message"] --> builder
    rules["rules.parquet, rulesets.parquet"] --> builder
    stepb["stepb_labels.parquet<br/>lead verdict, severity, cited rules"] --> resolver["PairLabelResolver"]
    owner["dev_human_labels.jsonl<br/>the owner's labels"] --> resolver
    resolver --> builder["TrainingDataBuilder"]
    dev["dev_draw.jsonl<br/>the owner's dev pairs"] --> builder
    extras["ExtraExample (optional)"] -.-> builder
    builder --> out["training_examples.jsonl, training_rulesets.jsonl<br/>training_data_report.json"]
```

## Choices

- **One row per (pair, fold).** `TrainingExample` is the long format of D42: a pair is a `test` row in
  the fold of its message and a `train` row in the folds that are neither that one nor the one that holds
  its ruleset out, and the label is the label of the pair in every row. The rows come from the pairs table
  as they are; nothing is added or moved. `TrainingData` rejects, when the rows are built, a pair twice in
  a fold, a channel in both the training and the test rows of a fold, and a held-out ruleset in a training
  row of its fold; `training_data_build` also depends on `enrichment_invariants_report.json`, so a leak
  found by the split invariants stops the pipeline before this stage.
- **The label.** The owner's label wins over the lead model's (`PairLabelResolver`). A "can't judge"
  record of the owner (`skipped`) changes nothing. The lead model is `stepb_labelling.lead_model`; the
  second model's opinion is not used. A pair with no Step-A hit is V0, severity 0, no rule, which is how
  `labeling_stepb` labels it (D7, D43). A pair the lead refused or failed has no label and is left out
  and counted (`lead_failed`), never V0; an owner label gives a label to such a pair.
- **Unlabelled pairs are limited.** The build stops with `TrainingDataBuildError` when the share of
  pairs left out as `lead_failed` is above `training_data.max_unlabelled_fraction` (0.02), since the
  rest would be a biased subset, and when `stepb_labels.parquet` has no row at all for a pair the owner
  has not labelled (`no_label`): that is a partial Step-B run (for example `stepb_labelling.pair_limit`
  set), which must not feed training. The share is in the report as `unlabelled_fraction`.
- **Pairs the minors guard flags are left out of every fold.** The same `MinorPairScreen` as the pilot
  and dev exports reads the message (as the annotator would, with the cut-off bot invocation) and the
  parent of each pair; a flagged pair has no row, as train or as test, and is counted as
  `minor_excluded` (D44). They count neither as labelled nor as unlabelled in the fraction.
- **The owner's dev pairs are held out of training.** D43 says the dev draw is the owner's, leaves it out
  of the pilot, and keeps the pairs of the same messages out too; D42 does not say whether it may be
  trained on. The conservative choice: no training row carries the message of a dev pair, whatever its
  ruleset (`DevHoldOut`, counted as `dev_message`), and none replies to one: a training row whose
  parent is a dev message is left out too, because the parent is shown to the model (counted apart as
  `dev_parent`). The test rows stay, with the owner's label, so they are gold test items. The owner's other labels, when there are any, are used in every row.
  The draw must exist (`DevDrawFile`), or the stage stops.
- **Weights.** `inclusion_probability` is that of `pair_sampling.parquet`, the single source of D44; the
  loss weight is its inverse. A pair with no entry stops the build.
- **Attributes.** The platform is that of the ruleset, the rule type that of the primary rule (the first
  one cited, null for V0), the channel that of `message_partitions.parquet` (an external set or thread
  is one channel, D44). `contrast_pair_id`, `identity_group`, `dialect` and `cluster_novelty` are null:
  the evaluation fills or ignores them.
- **No randomness, no seed.** The build is a deterministic join; the same files give the same rows.

## The seam for synthetic examples

The owner's synthetic V2 and V3 examples (about 1,100) reach the build as `BuildInputs.extras`, a
tuple of `ExtraExample` (example id, ruleset id, language, message with optional parent, verdict,
severity, cited rules). `TrainingDataSources.read` reads `synthetic_kept.jsonl` of
`synthetic_check.output_dir`, the examples the hosted panel of `labeling_synthetic_check` confirmed
(`labeling/README.md`), through `SyntheticStore` and turns each into an `ExtraExample` (`extras_of`): the
label is the one the example was written for (its target verdict and severity, never the panel's), the
cited rule is its one `rule_id`, and its parent, when it has one, is the `parent` of its `MessageText`,
so the training row has a parent as a pool pair does. The minors guard runs over them again, as over
the pool's pairs, and a flagged example gets no row and is counted as `synthetic_minor_excluded`. The file must exist (`SyntheticExampleError`
otherwise) and may be empty; the stage declares it as a dependency in `dvc.yaml`.

The builder gives each extra example one training row in every fold that does not hold its ruleset out
(the fold is the one with the ruleset's held-out test rows in the pairs table), so it is never a test row
and never in a held-out ruleset's fold. Its pair id is `<ruleset id>|synthetic-<example id>`, its channel
is `synthetic` (never a pool channel), its inclusion probability is 1, and the report counts it under the
source `synthetic` and the label origin `synthetic`. Its label is checked as any other (the valid grid of
D7, V0 citing no rule, cited ids of its ruleset).

**The inner validation split never trains on a validation ruleset's synthetic rows.** `FoldRunner`
splits the training rows of a fold into training and validation rows by ruleset and channel
(`InnerSplitter`). That split treats the channel `SYNTHETIC_CHANNEL_ID` (in `core`, where `models`
can read it) specially: a row of that channel is never validation and is not a channel that is set
aside. A synthetic row of a ruleset that is not set aside is a training row; a synthetic row of a
ruleset that is set aside for validation is dropped (`synthetic_validation_ruleset`, reported as
`FoldReport.n_dropped_synthetic_by_inner_split`), so no ruleset the model is validated on has
synthetic rows that train it. The outer split needs nothing from the split: `ExtraExpander` emits no
row in the fold that holds the ruleset out, and `TrainingData` rejects a train row of a held-out
ruleset in a fold.

## The report

`training_data_report.json` (a DVC metrics file, counts only) says how many rows and pairs there are in
all, and the rows by verdict, fold, role, source (the stratum of the sampling design, `synthetic` for
extras) and label origin (`lead`, `human`, `synthetic`), the verdicts per fold and role (`<fold>/<role>`),
and what was left out by reason (`no_label`, `lead_failed`, `dev_message`, `dev_parent`,
`minor_excluded`), each as pairs and rows, and `unlabelled_fraction`. It
also counts the dev pairs, the owner's labels in use, those whose verdict differs from the lead's, and
those that name no pair of the pool.

## Running it

```
uv run dvc repro --single-item training_data_build
uv run python -m banhammer.stages.training_data_build
```

Both read the artifacts of the stages above it in `dvc.yaml`; neither needs a judge, a GPU or a network.
The outputs hold message text and are private DVC data (H14).

## Tests

```
uv run pytest tests/training_data tests/stages/test_training_data_entry_point.py
```

They run on a synthetic pool of three folds and three rulesets (`tests/training_data_scenario.py`) and
need no data under `data/`.
