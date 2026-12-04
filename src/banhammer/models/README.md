# models

`models` is the S5 step: the part of the classifier that needs no labels. It holds the ordinal
severity loss, the joint decode of verdict and severity, the rule-conditioned cross-encoder, the
flat baseline, the input layout and batching, the keyword matcher, the benchmark that times
the candidate encoders, and the training of one outer fold: the training input contract, the
trainer, temperature scaling (D9), the predictions the evaluation reads, and an entry point that
runs the whole cycle on synthetic data. It has not trained on real labels (they wait for the judge
labels, S4) and has no DVC stage yet; [Training one fold](#training-one-fold) describes the stage
to add.

The package sits in the pipeline layer and imports only `core`, which the import-linter contract
in `pyproject.toml` enforces. It does not read `pairs.parquet`: it takes plain records
(`MessageText`, `RuleItem`, `MessageLabels`) and tensors, so whoever reads the pairs builds them.

## Contents

- [Data flow](#data-flow)
- [Modules](#modules)
- [The input layout](#the-input-layout)
- [The keyword matcher](#the-keyword-matcher)
- [Training one fold](#training-one-fold)
- [The throughput benchmark](#the-throughput-benchmark)
- [Pickle-only encoders](#pickle-only-encoders)
- [Configuration](#configuration)
- [Choices recorded](#choices-recorded)
- [Decisions of 2026-12-03](#decisions-of-2026-12-03)
- [Running the tests](#running-the-tests)
- [See also](#see-also)

## Data flow

```mermaid
flowchart TD
    rec["MessageText + RuleItems"] --> builder["InputBuilder<br/>one id sequence per item"]
    builder --> enc["EncodedMessage (+ MessageLabels)"]
    enc --> batcher["LengthGroupedBatcher<br/>items of a message stay together"]
    batcher --> coll["PaddingCollator<br/>pads to the longest row"]
    coll --> batch["ModelBatch"]
    batch --> clf["RuleConditionedClassifier<br/>violation, severity, max-pooled verdict"]
    batch --> flat["FlatBaseline<br/>verdict, severity"]
    clf --> loss["MultiTaskLoss<br/>l1 BCE + l2 CLM + l3 CE"]
    clf --> dec["JointDecoder<br/>argmax on the valid grid"]
```

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `ordinal.py` | `CumulativeLinkLoss` | D18: ordered cutpoints, severity probabilities and `-log P(s = y)`, in float32 and log space. |
| `joint_decoder.py` | `JointDecoder`, `JointDecision` | D7: argmax over the valid (verdict, severity) grid of `core`, and the share of raw predictions outside it. |
| `classifier.py` | `RuleConditionedClassifier` | Doc 6.1: shared encoder, per-item violation and severity heads, max over items into the verdict head, citation and severity of the cited item. |
| `baseline.py` | `FlatBaseline` | The same encoder on the message alone. |
| `multi_task_loss.py` | `MultiTaskLoss` | `L = l1 BCE + l2 CLM + l3 CE`; owns the cutpoints. |
| `pooled_encoder.py` | `PooledEncoder` | Runs an injected encoder and reads its first token. |
| `input_builder.py` | `InputBuilder` | Doc 4.5: the text layout, truncation and special tokens. |
| `batching.py` | `PaddingCollator`, `LengthGroupedBatcher`, `ModelBatch`, `BatchTargets` | D25: dynamic padding and length-grouped batches. |
| `keywords.py` | `TextNormalizer`, `KeywordMatcher`, `KeywordHit` | D10: Aho-Corasick over normalized text with an offset map. |
| `synthetic_messages.py`, `throughput.py`, `throughput_runner.py`, `throughput_main.py`, `encoder_loader.py` | `SyntheticMessages`, `ThroughputBenchmark`, `ThroughputRunner`, `EncoderLoader` | The throughput benchmark and its entry point. |
| `training_records.py`, `training_store.py` | `TrainingExample`, `TrainingData`, `FoldData`, `RulesetDefinition`, `TrainingDataStore` | The training input contract and its two JSONL files. |
| `synthetic_training_data.py`, `synthetic_stack.py`, `synthetic_cycle.py` | `SyntheticTrainingData`, `SyntheticSpec`, `SyntheticStack` | A synthetic cross-validation, a tiny random encoder with a word-level tokenizer, and the cycle on them (entry point). |
| `inner_split.py`, `example_encoder.py`, `epoch_batches.py` | `InnerSplitter`, `ExampleEncoder`, `EpochBatches` | The inner train/validation split, the labelled inputs of an example, the epoch's batches with context dropout. |
| `trainer.py`, `early_stopping.py`, `validation_metric.py`, `validation_evaluator.py`, `weighting.py` | `FoldTrainer`, `EarlyStopping`, `ValidationEvaluator`, `verdict_quadratic_kappa`, `weighted_mean` | AdamW with warmup, accumulation, clipping; early stopping on the verdict QWK; sample-weighted means. |
| `autocast_loss.py`, `checkpoints.py`, `training_metrics.py`, `training_outcome.py`, `trainable_model.py` | `AutocastedLoss`, `CheckpointStore`, `DvcLiveMetrics`, `TrainingOutcome` | bf16 autocast, safetensors checkpoints, DVCLive. |
| `scoring.py`, `temperature.py`, `prediction_frame.py` | `ScoreCollector`, `TemperatureScaler`, `PredictionFrameBuilder` | Scores in inference mode, temperature fit (D9), the frame of `evaluation`. |
| `fold_runner.py`, `fold_artifacts.py`, `fold_main.py` | `FoldRunner`, `FoldReport`, `FoldArtifacts` | One fold end to end; `fold_main` is the entry point for a real encoder. |
| `records.py`, `outputs.py`, `settings.py`, `constants.py`, `errors.py` | | Plain records, model outputs, settings (`models`, `benchmark`, `training`), fixed facts, exceptions. |

## The input layout

For one rule item the input is `<s> Context: <parent tail> Message: <target> </s></s> <rule text>
Scope: <scope> Exceptions: <exceptions> </s>` for XLM-R; the special tokens are those the
tokenizer's own pair template adds, so the other encoders get theirs. The markers are plain text
(doc 4.5). Truncation, in order:

1. the parent keeps its last `models.layout.context_max_tokens` (128) tokens;
2. if the input is over `models.layout.max_length` (512), the message loses tokens from its end;
3. only if the message would keep no token, the parent gives up more tokens from its start, and
   the context is dropped when none are left;
4. the rule item is never cut: a rule item that leaves no room for a message token is an
   `InputTooLongError`.

`encode(..., with_context=False)` leaves the parent out, which is the context dropout of the
training (about 0.3, drawn by the caller). `encode_message_alone` is the flat baseline's input.

## The keyword matcher

`TextNormalizer` cuts the text into clusters (a character and the combining marks after it)
and puts each cluster in NFKC, which composes `n` and a combining tilde into `ñ` (a decomposed
`año` matches `año`) and turns fullwidth and other compatibility forms into plain ones
(`Ｐuta` is `puta`). It then casefolds, strips accents (but keeps `ñ`: `ano` and `año` differ),
drops zero-width characters (U+200B to U+200D, U+2060, U+FEFF) and maps `0 1 3 4 5 7` to
`o i e a s t`. `@` and `$` become `a` and `s` only between letters or digits (`p@ta` is `pata`);
at the start or end of a word they stay symbols, so a mention such as `@puta` still matches
`puta`. A run of `models.keywords.repeat_fold_min` or more equal characters folds to one (`hdpppp`
to `hdp`; the double `rr` of `perro` stays). Every normalized character keeps the span of the
original cluster it came from, so a hit is reported as a range of the original text; the keywords
go through the same path. With `models.keywords.whole_word` a hit must not touch a letter or
digit (`puta` is not found in `computadora`). Stemming (the Snowball step of doc 7.2) and the
insertion of highlight markers are not built.

## Training one fold

```mermaid
flowchart TD
    data["TrainingData<br/>examples.jsonl + rulesets.jsonl"] --> fold["fold k: train rows, test rows"]
    fold --> split["InnerSplitter<br/>by ruleset and channel"]
    split --> trainer["FoldTrainer<br/>early stopping on validation QWK"]
    trainer --> ckpt["checkpoint.safetensors<br/>(best epoch)"]
    trainer --> scaler["TemperatureScaler<br/>validation verdict logits"]
    scaler --> frame["PredictionFrameBuilder<br/>logits / T, joint decode"]
    frame --> pred["predictions.parquet<br/>the frame of evaluation"]
```

**Input contract.** `TrainingExample` is one row of the long format of D42: pair id, ruleset id,
`fold`, `role` (train or test), `ruleset_heldout`, the message and its parent, verdict, severity,
the cited rule ids, `inclusion_probability` (the loss weight is its inverse) and the attributes the
evaluation slices on. The model validators reject a row that breaks the grid of D7, a V0 that cites
a rule, a rule cited twice and a held-out ruleset in a training row; `TrainingData` rejects a pair
twice in one fold, an unknown ruleset or citation, a channel in both the training and the test rows
of a fold, and a held-out ruleset in the training rows of its fold. It lives in `models` because
`models` imports only `core`; [`training_data`](../training_data/README.md) builds it from
`pairs.parquet` and the labels and imports it from `banhammer.models`. `TrainingDataStore` reads and
writes the two JSONL files
`examples.jsonl` and `rulesets.jsonl`; its errors name the file and the line and never quote it
(H12).

**Weights.** The inclusion probability of a row has one source: the `pair_sampling.parquet` written
by the enrichment build (D44). `TrainingExample.inclusion_probability` stays as the field the
trainer reads, and `training_data` fills it from that table; nothing here reads
or writes the table, and the synthetic generator sets its own values. Each of the three loss terms is the self-normalised weighted mean
`sum(w * l) / sum(w)`: a message weighs `1 / inclusion_probability`, and each item of a message
carries the weight of its message in the violation term. With every weight 1 it equals the plain
mean, so the loss of the benchmark does not change. The sum in the denominator is that of the
batch: the loss is a self-normalised importance (ratio) estimator, slightly biased and consistent,
chosen on purpose over a fixed per-epoch normaliser (noisier, and the length-grouped batches differ
in total weight). A partial accumulation group at the end of an epoch is averaged over the batches
it holds, not over `training.accumulation_batches`.

**Inner split.** The training rows of the fold are split by ruleset and by channel
(`training.validation`): a row goes to validation when its ruleset and its channel are both
validation groups, to training when both are training groups, and is dropped when it mixes the two
(`FoldReport.n_dropped_by_inner_split` counts them). The validation rows are therefore unseen in
both ways, as the outer test set is. The rows of the channel `SYNTHETIC_CHANNEL_ID` (`core`), the
training-only synthetic examples of `training_data`, are the exception: they are never validation
rows and the channel is not drawn as a channel to set aside. A synthetic row of a ruleset that is not
set aside trains; one of a set-aside ruleset is dropped (reason `synthetic_validation_ruleset`,
`FoldReport.n_dropped_synthetic_by_inner_split`), so no validation ruleset has synthetic training
rows.

**Training.** One process trains one fold. `Seeder` seeds Python, NumPy and torch from
`core.seed`; the generators of the split and of the batches are named streams of it. Weights are
float32 and the forward pass runs under bf16 autocast (`AutocastedLoss`); the loss is float32.
AdamW with a linear warmup (`training.warmup_steps`) and then a constant rate, gradient accumulation
(`training.accumulation_batches`), clipping at `training.max_grad_norm`, a bounded loop over
`training.max_epochs`, and a `NonFiniteLossError` when a loss is not finite. Batches are
length-grouped (D25), with the parent dropped from a message with probability
`training.context_dropout` (doc 4.5). After every epoch the validation messages are scored in
inference mode and decoded jointly, and `verdict_quadratic_kappa` (D26, D30) is compared with the
best so far: `EarlyStopping` stops after `training.patience` epochs without an improvement of
`training.min_delta`, and the best epoch is reloaded from the checkpoint at the end. The kappa is
unweighted on purpose (see `ValidationEvaluator`) and computed on uncalibrated logits, so it is a
selection score and not the kappa of the final predictions. The checkpoint
is safetensors only (`CheckpointStore`). The kappa is `nan` when it is undefined (one class on both
sides), which counts as no improvement.

**Calibration (D9).** `TemperatureScaler` fits one temperature that divides the verdict logits of
the validation rows (L-BFGS on the log of the temperature, bounded by `training.calibration`),
weighted as in training. The likelihood it minimises is that of the distribution the frame writes,
`P'(v) = softmax(logits / T + o)` with `o` the log-probability of the best valid severity of each
verdict (`JointDecoder.verdict_offsets`), not that of the verdict head alone: the joint decode can
choose a verdict the head would not, and `P'` is what the evaluation reads. The severity head has no
temperature. This is a deviation from D9 (owner decision 2026-12-04, recorded in `doc.md`). The
one inner validation cell is a second, also recorded in `doc.md`: D42 specifies an inner grouped CV
and calibration on its out-of-fold predictions, and the first real run uses the single cell, with
the dropped rows counted in `fold_report.json`; a refit on all training rows or an inner CV is
revisited once real row counts are known. A fit that ends on a bound sets `at_bound` and logs a
warning. The scores come from inference mode, which autograd cannot use, so the scaler
clones them and raises `CalibrationError` if it is itself called inside inference mode. The
temperature divides the verdict logits before the decode. The severity is not scaled: its
cumulative-link model has no logits to divide.

**Predictions.** The test rows of the fold are scored with context, divided by the temperature,
decoded on the valid grid (D7) and written to `predictions.parquet` with the 22 columns
`evaluation.parse_frame` reads (`PredictionColumn` mirrors `evaluation.Column`; a test pins the
equality). The probability columns are `P'(v) = P(v) * max_valid P(s)` renormalised, the
distribution of the decoded verdict, so that `pred_verdict` is always the most probable verdict
as `parse_frame` requires; `pred_rule` is null for V0 and for the flat baseline.
`cluster_novelty` is left null, for the evaluation to fill (`NoveltyLabeller`).

**Outputs of a fold**, in `<training.output_dir>/<encoder slug>/<kind>/fold_<k>/` (the slug is the model id with `/` as `--`, `encoder_slug`: an id that is not shaped like a Hub repository id is refused, and so are two listed encoders with one slug; a
synthetic run uses `<training.output_dir>/synthetic/fold_<k>/`):

| File | Content |
|---|---|
| `checkpoint.safetensors` | The weights of the best epoch. |
| `predictions.parquet` | The test rows' predictions, the frame of `evaluation`. |
| `calibration.json` | Temperature, number of rows, NLL before and after, and `at_bound`: true when the fit ended on a limit of `training.calibration` (a warning with counts is logged too). |
| `fold_report.json` | Sizes, the epochs (losses, kappa, learning rate), the best epoch, the off-grid share. |
| `metrics.json`, `plots/` | DVCLive: the training curves and the summary (best epoch, temperature). |

**Running it on synthetic data**, on the CPU, with no download:

```
uv run python -m banhammer.models.synthetic_cycle --fold 1 --output-dir <dir>
uv run python -m banhammer.models.synthetic_cycle --kind flat --max-epochs 3 --learning-rate 0.003
```

It draws a synthetic cross-validation (the label follows trigger words, so there is something to
learn), builds a tiny random one-layer encoder (`SyntheticStack`) and runs `FoldRunner`. The
`training.learning_rate` of `params.yaml` is for real encoders; the two options override the
learning rate and the epoch limit for a smoke run. The predictions mean nothing; the point is that
the path from the examples to the frame of `evaluation` runs. With a rate of 0.003 and 30 epochs a
tiny encoder reached an accuracy of 0.69 against 0.57 for the majority class on the synthetic test
rows, which shows the loss moves the model.

**Running it on a real encoder**, once the training data exist:

```
uv run python -m banhammer.models.fold_main <model id of benchmark.encoders> --fold 1
```

It loads the pinned snapshot (`EncoderLoader.snapshot`, then the tokenizer from the local snapshot
only), reads `training.data_dir` and writes the outputs above. It was tested with a locally saved
tiny snapshot, never with a downloaded encoder.

**The DVC stage to add.** Nothing registers it: the tests of `dvc.yaml` require every module of
`stages/` to be a stage and every `cmd` to run a module of `stages/`, and the entry points live
here, like `throughput_main`. When the training data are a DVC output, add a thin
`stages/train_fold.py` that calls `banhammer.models.fold_main.main`, and a `foreach` over the five
folds:

```yaml
train_fold:
  foreach: [1, 2, 3, 4, 5]
  do:
    cmd: python -m banhammer.stages.train_fold <model id> --fold ${item}
    deps: [${training.data_dir}]
    params: [core.seed, ..., training.learning_rate, ...]
    outs: [${training.output_dir}/<encoder id>/rule_conditioned/fold_${item}]
```

`params:` lists every leaf key the stage reads, one by one (H7); `Params.read_keys()` of
`fold_main` gives them. `tests/stages/test_dvc_pipeline.py` also compares file names with the
constants of the packages in its `FILE_NAMES`, which would need `banhammer.models` (the
`*_FILE_NAME` constants are exported from it). The flat baseline is the same command with
`--kind flat`. It needs the GPU box, and not while the judge is up (D27). The Llama Guard QLoRA is
not built.

## The throughput benchmark

It answers D26's question "does it fit and how fast": it trains a `RuleConditionedClassifier`
for `benchmark.steps` timed steps (after `benchmark.warmup_steps`) on synthetic inputs, with
`benchmark.messages_per_step` messages of `benchmark.items_per_message` rule items each, in
fp32 master weights (`benchmark.dtype`) with the forward pass under bf16 autocast
(`benchmark.autocast_dtype`) and the attention implementation of each encoder (SDPA, except
`eager` for the two mDeBERTa models), and reports sequences per second,
non-padding tokens per second and the peak CUDA memory.

The input lengths come from `benchmark.lengths`: three lists of sample token lengths (message,
parent, rule item); each draw picks one at random. The values in `params.yaml` are estimates.
Before the real run, replace them with quantiles of the real lengths (8 to 20 evenly spaced
quantiles of each segment from the tokenized pairs).

**Do not run it while the judge holds the GPU (D27).** To run it, once the judge is down
(`docker compose --profile judge down`):

1. The revisions of the five encoders are pinned in `benchmark.encoders` (looked up on the Hub on
   2026-12-03, all MIT). `microsoft/mdeberta-v3-base` and `jhu-clsp/mmBERT-base` publish only
   `pytorch_model.bin`; see [Pickle-only encoders](#pickle-only-encoders) for the one step that
   must be done before they can run.
2. Run one encoder at a time, from the repository root:

   ```
   docker compose --profile train run --rm work python -m banhammer.models.throughput_main FacebookAI/xlm-roberta-base
   ```

   and again with `microsoft/mdeberta-v3-base`,
   `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `jhu-clsp/mmBERT-base` and
   `FacebookAI/xlm-roberta-large`.
3. Each run writes `throughput_<id with / as ->.json` to `benchmark.output_dir`
   (`data/models/benchmark`) and logs one line.

The unit tests run a tiny random encoder for a few steps on the CPU; they never download a model
and never use the GPU.

## Pickle-only encoders

Two encoders publish only `pytorch_model.bin`. Everywhere else the project refuses a pickle
(`core.verify_snapshot`). `core.pickle_weights.PickleWeightsConverter` is the one exception, and
it applies only to the models listed in `core.constants.PICKLE_ONLY_WEIGHTS`, each with its pinned
commit and the sha256 of its file:

1. the config and tokenizer files come through `download_snapshot` (JSON and text only);
2. the one file `pytorch_model.bin` is downloaded at the pinned commit into a temporary directory;
3. the file is opened once: its sha256 is computed from the stream and compared with the recorded
   one, and only if they agree is the same stream read as a pickle;
4. it is read with `torch.load(stream, weights_only=True, map_location="cpu")` and must be a flat
   dict of `str` to tensor, otherwise `InvalidPickleWeightsError`;
5. the tensors are saved as `model.safetensors` next to the config files in a temporary directory
   beside `benchmark.converted_dir/<model>/<revision>` (`mkdtemp`), together with
   `conversion.json`, which records the source sha256 and the sha256 of every other file; the
   directory is renamed into place, and the model is loaded from there;
6. on every later use the converted snapshot is checked again: the manifest must exist, its
   source sha256 must equal the pin, and the files present must be exactly the listed ones with
   the listed hashes, otherwise `ConvertedSnapshotError`. `benchmark.converted_dir` must be a
   relative path without `..`.
   The converted directory is 0700. The manifest detects corruption, partial writes and a
   naive file swap; it does not stop someone who can write the directory from rewriting it too.
   That person, as the same user on a private checkout, could edit the code as well, so this is
   the intended level (owner default, 2026-12-03).

The sha256 of both files was recorded on 2026-12-03 from the Hub's `lfs.oid` at the pinned
commits. To record one for a new revision (a revision in `params.yaml` that differs from the pin
is an error), take the `lfs.sha256` of `pytorch_model.bin` from
`https://huggingface.co/api/models/<id>/revision/<revision>?blobs=true`, and check it against the
file itself:

```
uv run hf download <id> pytorch_model.bin --revision <revision> --local-dir <empty temporary directory>
sha256sum <empty temporary directory>/pytorch_model.bin
```

Both values must agree. Put the revision and the result in `PICKLE_ONLY_WEIGHTS`.
`trust_remote_code` is never set.

## Configuration

Three sections of `params.yaml` (`models`, `benchmark`, `training`), all settings models with no defaults.

| Key | Meaning |
|---|---|
| `models.loss.violation`, `.severity`, `.verdict` | l1, l2, l3 of the loss: start at 1.0 and are tuned on the CV folds. |
| `models.layout.max_length`, `.context_max_tokens` | The 512 window and the 128-token parent tail. |
| `models.keywords.repeat_fold_min`, `.whole_word` | The fold threshold and whole-word matching. |
| `models.head_dropout` | Dropout before the heads. |
| `benchmark.encoders` | Model id and pinned commit of each encoder of D26; all zeros is "not pinned". |
| `benchmark.steps`, `.warmup_steps`, `.messages_per_step`, `.items_per_message`, `.learning_rate` | The fixed training run. |
| `benchmark.dtype`, `.autocast_dtype` | `float32` weights and `bfloat16` autocast. |
| `benchmark.encoders[].attention` | `sdpa`, or `eager` for `DebertaV2` (the locked `transformers` raises `ValueError` for SDPA there; a test pins this). |
| `benchmark.violation_share` | Share of violated items in the synthetic labels. |
| `models.batching.max_rows`, `.chunk_factor` | Rows per batch; training shuffles chunks of `chunk_factor * max_rows` messages before length-grouping them. |
| `benchmark.converted_dir` | Where converted pickle-only snapshots go. |
| `benchmark.lengths.message`, `.parent`, `.rule` | Sample token lengths of the three segments. |
| `benchmark.output_dir` | Where the results go. |
| `training.data_dir`, `.output_dir` | The training examples and the outputs of the folds. |
| `training.dtype`, `.autocast_dtype` | As for the benchmark: float32 weights, bfloat16 autocast. |
| `training.learning_rate`, `.weight_decay`, `.warmup_steps`, `.max_grad_norm` | AdamW, linear warmup, clipping. |
| `training.max_epochs`, `.accumulation_batches`, `.patience`, `.min_delta` | The epoch limit, batches per optimizer step, early stopping on the verdict QWK. |
| `training.context_dropout` | Probability of dropping the parent of a message in training. |
| `training.min_calibration_rows` | A fold whose inner validation set is smaller is refused before it trains (`CalibrationError`). |
| `training.validation.ruleset_share`, `.channel_share` | Share of the rulesets and channels of the training rows held out for validation. |
| `training.calibration.max_iterations`, `.min_temperature`, `.max_temperature` | The L-BFGS iterations and the bounds of the temperature. |

## Choices recorded

- **Pooling.** The encoder is read at its first token. The max over items is taken on those
  vectors, before the heads (doc 6.1).
- **Dtype.** Weights, heads and cutpoints are float32 (`benchmark.dtype`) and the forward pass
  runs under autocast in bf16 (`benchmark.autocast_dtype`); the loss terms are computed in
  float32. The benchmark times that recipe, not pure bf16 weights.
- **Unused encoder parts.** The pooler of an `AutoModel` is never used and gets no gradient.
- **Temperature scaling (D9)** is not part of the classifier: `forward` returns the logits
  unscaled. `TemperatureScaler` fits it on the validation rows of a fold after training (see
  [Training one fold](#training-one-fold)).
- **Synthetic inputs.** Content ids are drawn from the ids that are not special (the special ids of
  the model configuration), and the layout is clipped as the real builder does: the parent first,
  then the message; a rule that leaves no room for a message token is an error.
- **Tokenizer of mDeBERTa (later).** Wiring `InputBuilder` to the mDeBERTa tokenizer will need its
  sentencepiece file (`spm.model`, a protobuf, not a pickle) allowed by the snapshot patterns, or
  a `tokenizer.json`; that is a later decision, and the benchmark needs no tokenizer.
- **Items of unequal number.** A message's items need not be as many as another's: the rows are
  laid out as `(messages, max_items)` with a mask for the max pooling and the citation.

## Decisions of 2026-12-03

Taken by the owner on the open questions of the first version of this package:

- **Training recipe:** fp32 master weights with bf16 autocast; the benchmark times it.
- **Loss weights:** `models.loss` starts at 1.0 for all three lambdas, tuned on the folds.
- **Flat baseline target:** the severity of the message's primary rule, built where the input is
  built (`InputBuilder.encode_flat`, `MessageLabels.primary_severity`): the violated rule item with
  the highest severity, 0 when no item is violated. The violation flag is "any item violated".
- **D10 normalization as built:** `ñ` is kept (also when written as `n` and a combining tilde),
  text is put in NFKC first, zero-width characters are dropped, the leet map is `0 1 3 4 5 7` and
  `@ $` only between word characters, runs of 3 or more equal characters fold to one, matching is
  whole-word by default. Stemming (the Snowball step of
  doc 7.2) is not built and needs a decision on a dependency. Highlight-marker insertion (doc 4.5)
  is not built either, because the marker strings are not defined; hits carry original offsets so
  it can be added.
- **Pickle-only encoders:** the local converter above, with a recorded sha256 per model and a
  manifest checked on reuse; its security audit found no blocker, and its minor findings are fixed.
- **Dependencies:** `transformers` and `tokenizers` are imported directly and are to be declared
  (`uv add transformers tokenizers`).

## Running the tests

```
uv run pytest tests/models
```

## See also

- `docs/reviews/architecture/doc.md`: 4.5, 6.1, 6.2, 6.3, 7.2, D7, D9, D10, D16, D18, D25, D26, D30, D42.
- `docs/training-plan.md` for the recipe and what stays to decide.
- `src/banhammer/evaluation/README.md` for the metrics these predictions feed.
