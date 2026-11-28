# stages

`stages` holds the entry points of the DVC pipeline. Each module is one stage in `dvc.yaml`:
it reads its `params.yaml` sections, builds the classes of the pipeline subpackages, runs them,
and writes the files that DVC tracks. The logic lives in `rules/` and `messages/`; this package
only wires it to the parameters and the file system.

`stages` is the top layer. The import-linter contract in `pyproject.toml` lets it import
`rules`, `messages` and the lower layers, and no other package imports it. Each stage module
defines a `Params` class that names the `params.yaml` sections it reads, and `dvc.yaml` declares
exactly those keys under `params:` (AGENTS.md H7). `tests/stages/test_dvc_pipeline.py` checks
that the two lists match.

## Contents

- [The pipeline](#the-pipeline)
- [Stages](#stages)
- [Running it](#running-it)
- [What blocks a run today](#what-blocks-a-run-today)
- [Not built yet](#not-built-yet)
- [See also](#see-also)

## The pipeline

The pipeline has two branches. The rule branch turns the curated rulesets into canonical rule
clusters, with two human review queues in the middle. The message branch turns the Discord
dataset into the message pool. The branches do not depend on each other yet.

```mermaid
flowchart LR
    rulesets["rulesets/*.yaml<br/>(git, written by hand)"] --> rules_atomize
    rules_atomize --> rules_parquet["processed/rules.parquet<br/>processed/rulesets.parquet"]
    rules_parquet --> rules_candidates
    rules_candidates --> candidate_pairs["processed/candidate_pairs.parquet"]
    rules_candidates --> entailment_queue["review/rules/entailment_review_queue.jsonl"]
    entailment_queue -. "human answers" .-> entailment_decisions["review/rules/entailment_decisions.jsonl<br/>(git, committed empty)"]
    rules_parquet --> rules_canonicalize
    candidate_pairs --> rules_canonicalize
    entailment_decisions --> rules_canonicalize
    split_decisions["review/rules/split_decisions.jsonl<br/>(git, committed empty)"] --> rules_canonicalize
    rules_canonicalize --> clusters["processed/canonical_clusters.parquet<br/>processed/saturation_curve.parquet"]
    rules_canonicalize --> split_queue["review/rules/split_review_queue.jsonl"]
    split_queue -. "human answers" .-> split_decisions

    raw_dataset["jef1056/discord-data<br/>(Hugging Face, pinned revision)"] --> messages_ingest
    messages_ingest --> raw_dir["messages/raw/ (downloaded files, ingest only)"]
    messages_ingest --> raw_messages["messages/raw_messages.parquet<br/>messages/ingest_report.json"]
    raw_messages --> messages_build
    messages_build --> messages_out["messages/messages.parquet<br/>messages/messages_manifest.json<br/>messages/translation_calibration.jsonl"]
```

The `processed/`, `messages/` and `raw/` directories are under `data/` (`rules.output_dir`,
`messages.output_dir`, `messages.raw_dir`). The `review/rules/` directory is git-tracked
(`rules.review_dir`). The queues in it are DVC outputs, and git ignores them.

## Stages

Every stage runs as `python -m banhammer.stages.<name>` from the repository root. The
"Waits on" column names the human step that must finish before the stage can do its job.

| Stage | Command | Reads | Writes | Waits on |
|---|---|---|---|---|
| `rules_atomize` | `python -m banhammer.stages.rules_atomize` | `rulesets/*.yaml`; `rules.output_dir`, `rules.rulesets_dir` | `rules.parquet`, `rulesets.parquet` | Curators writing the rulesets into `rulesets/` |
| `rules_candidates` | `python -m banhammer.stages.rules_candidates` | `rules.parquet`, `rulesets.parquet`; LaBSE and the NLI model; `embedder.*`, `rules.*` (search, NLI, thresholds), `core.seed` | `candidate_pairs.parquet`, `entailment_review_queue.jsonl` | Nothing, but its queue is the input of the next human step |
| `rules_canonicalize` | `python -m banhammer.stages.rules_canonicalize` | `rules.parquet`, `rulesets.parquet`, `candidate_pairs.parquet`, `entailment_decisions.jsonl`, `split_decisions.jsonl`; `rules.diameter_max`, `rules.saturation_step`, `embedder.*`, `core.seed` | `canonical_clusters.parquet`, `saturation_curve.parquet`, `split_review_queue.jsonl` | Answers to `entailment_review_queue.jsonl`, then to `split_review_queue.jsonl`. It fails with `ReviewPendingError` while a pair or flagged cluster has no answer |
| `messages_ingest` | `python -m banhammer.stages.messages_ingest` | `messages.source.*` (repo, pinned revision, files, columns), `messages.raw_dir`, `messages.output_dir` | `raw_messages.parquet`, `ingest_report.json`, the downloaded files in `messages/raw/` | A pinned dataset revision in `params.yaml`, after the terms check (proposal 4.6) |
| `messages_build` | `python -m banhammer.stages.messages_build` | `raw_messages.parquet`, `ingest_report.json`; `messages.source.*`, `messages.output_dir`, `messages.*` (language, dedup, calibration, sampling), `embedder.*`, `core.seed` | `messages.parquet`, `messages_manifest.json`, `translation_calibration.jsonl` | Nothing in code. The thresholds `translation_threshold` (D13) and `confidence` (D19) are provisional and await hand-checked samples |

Notes that matter for a reader:

- The rules stages write their queues with the decision files beside them. `rules_canonicalize`
  lists the two decision files as dependencies, so DVC reruns it when a reviewer saves an answer.
- DVC deletes a stage's outputs before the stage runs. Under `dvc repro`, a canonicalize run that
  stops on a pending review leaves no split queue, not a stale one. See
  [rules](../rules/README.md#review-loop).
- Each stage reads only the `params.yaml` keys it declares. Changing `rules.diameter_max` reruns
  `rules_canonicalize` and not the NLI scoring of `rules_candidates`.
- Every `main()` calls `core.stage_runtime.start_stage` first, which configures logging and loads
  the stage's `Params` from `params.yaml`. The stages that draw random numbers (`rules_candidates`,
  `rules_canonicalize`, `messages_build`) then call `seed_and_select_device`, which seeds the
  generators from `core.seed` and picks the device. `rules_atomize` and `messages_ingest` only
  call `start_stage`.

## Running it

Run everything from the repository root.

| Task | Command |
|---|---|
| Run every stage that is out of date | `uv run dvc repro` |
| Run one stage, and any upstream stage that is out of date | `uv run dvc repro rules_canonicalize` |
| Run an experiment with overridden parameters (host only) | `uv run dvc exp run` |
| Run the pipeline in the `work` container (no experiments) | `docker compose --profile train run --rm work uv run dvc repro` |
| Run one stage by hand, outside DVC | `uv run python -m banhammer.stages.rules_atomize` |

`dvc exp run` writes Git refs, so it runs on the host only. The `work` container mounts `.git`
read-only (see [docs/docker.md](../../../docs/docker.md)). Run the stages on the GPU box with the
`train` profile, and stop the `judge` profile first (D27). The judge profile does not run any
stage yet.

## What blocks a run today

- **No rulesets.** `rulesets/` holds only `.gitkeep`, so the rules stages have no input. The
  rules stages have not been run against an empty directory, so what they write then is
  unverified.
- **The messages revision is a placeholder on purpose.** `messages.source.revision` in
  `params.yaml` is the all-zero hash. `SourceSettings` rejects it when `messages_ingest` loads
  its parameters, with a message that names the repository and asks for a commit hash.
  `messages_build` fails the same way at params load, because its `BuildSettings` includes
  `source`, so both message stages stop before they read any data. Set it
  only after the terms check of proposal 4.6, and after confirming the column names (see
  [Getting the data](../../../README.md#getting-the-data)).
- **Review answers are needed before canonicalize finishes.** The decision files are committed
  empty, so every entailment and split review is pending until someone answers it.
- **First run downloads models.** `rules_candidates` loads the NLI model and LaBSE, and `rules_canonicalize`
  and `messages_build` load LaBSE. Each model is pinned by revision. The machine
  needs network access once, and the Hugging Face cache keeps the files afterwards.

## Not built yet

The pipeline stops at the message pool and the rule clusters. Stages for S3 (pairs and folds),
S4 (labeling with the judge), S5 (classifier training), S6 (policy engine) and S7 (evaluation)
do not exist. The workstreams table in [docs/workstreams.md](../../../docs/workstreams.md) gives
their order.

## See also

- [rules](../rules/README.md): the atomize, candidate and canonicalize logic, and the review loop.
- [messages](../messages/README.md): the ingest and build logic, and the privacy rules for message text.
- [core](../core/README.md): `Seeder`, `ParamsFile`, `StageParams` and `select_device`.
- [embeddings](../embeddings/README.md): the LaBSE embedder and the exact neighbour search.
- [docs/rules.md](../../../docs/rules.md): the ruleset YAML format and the review file formats.
- [docs/docker.md](../../../docs/docker.md): the `work` and `judge` profiles.
