# models

`models` is the S5 step: the part of the classifier that needs no labels. It holds the ordinal
severity loss, the joint decode of verdict and severity, the rule-conditioned cross-encoder, the
flat baseline, the input layout and batching, the keyword matcher, and the benchmark that times
the candidate encoders. It does not train on real labels (that waits for the judge labels, S4),
does not calibrate (temperature scaling, D9, comes after training) and has no DVC stage.

The package sits in the pipeline layer and imports only `core`, which the import-linter contract
in `pyproject.toml` enforces. It does not read `pairs.parquet`: it takes plain records
(`MessageText`, `RuleItem`, `MessageLabels`) and tensors, so whoever reads the pairs builds them.

## Contents

- [Data flow](#data-flow)
- [Modules](#modules)
- [The input layout](#the-input-layout)
- [The keyword matcher](#the-keyword-matcher)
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
| `records.py`, `outputs.py`, `settings.py`, `constants.py`, `errors.py` | | Plain records, model outputs, settings (`models`, `benchmark`), fixed facts, exceptions. |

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

Two sections of `params.yaml`, both settings models with no defaults.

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

## Choices recorded

- **Pooling.** The encoder is read at its first token. The max over items is taken on those
  vectors, before the heads (doc 6.1).
- **Dtype.** Weights, heads and cutpoints are float32 (`benchmark.dtype`) and the forward pass
  runs under autocast in bf16 (`benchmark.autocast_dtype`); the loss terms are computed in
  float32. The benchmark times that recipe, not pure bf16 weights.
- **Unused encoder parts.** The pooler of an `AutoModel` is never used and gets no gradient.
- **Temperature scaling (D9)** is not here. It takes the logits of out-of-fold predictions after
  training; `RuleConditionedClassifier.forward` returns them unscaled for that reason.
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

- `docs/reviews/architecture/doc.md`: 4.5, 6.1, 6.2, 6.3, 7.2, D7, D9, D10, D16, D18, D25, D26, D30.
- `src/banhammer/evaluation/README.md` for the metrics these predictions feed.
