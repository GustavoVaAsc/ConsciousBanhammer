# stages

`stages` holds the entry points of the DVC pipeline. Each module is one stage in `dvc.yaml`:
it reads its `params.yaml` sections, builds the classes of the pipeline subpackages, runs them,
and writes the files that DVC tracks. The logic lives in `rules/`, `messages/`, `pairing/`, `labeling/`
and `evaluation/`; this package only wires it to the parameters and the file system.

`stages` is the top layer. The import-linter contract in `pyproject.toml` lets it import
the pipeline subpackages and the lower layers, and no other package imports it. Each stage module
defines a `Params` class that names the `params.yaml` sections it reads, and `dvc.yaml` declares
exactly those keys under `params:` (AGENTS.md H7). `tests/stages/test_dvc_pipeline.py` checks
that the two lists match.

## Contents

- [The pipeline](#the-pipeline)
- [Stages](#stages)
- [The power simulation](#the-power-simulation)
- [Running it](#running-it)
- [What blocks a run today](#what-blocks-a-run-today)
- [Not built yet](#not-built-yet)
- [See also](#see-also)

## The pipeline

The pipeline has two branches that meet in S3. The rule branch turns the curated rulesets into
canonical rule clusters, with two human review queues in the middle. The message branch turns the
Discord dataset into the message pool, and the command filter reads that pool. `pairs_build` pairs the two and assigns the test partition
and the folds, and `split_invariants` blocks the pipeline if the split leaks.

```mermaid
flowchart LR
    rulesets["rulesets/*.yaml<br/>(git, written by hand)"] --> rules_atomize
    rules_atomize --> rules_parquet["processed/rules.parquet<br/>processed/rulesets.parquet"]
    rules_parquet --> rules_candidates
    entailment_decisions["review/rules/entailment_decisions.jsonl<br/>(git)"] -. "decided pairs left out" .-> rules_candidates
    rules_candidates --> candidate_pairs["processed/candidate_pairs.parquet"]
    rules_candidates --> entailment_queue["review/rules/entailment_review_queue.jsonl"]
    entailment_queue -. "human answers" .-> entailment_decisions
    rules_parquet --> rules_canonicalize
    candidate_pairs --> rules_canonicalize
    entailment_decisions --> rules_canonicalize
    split_decisions["review/rules/split_decisions.jsonl<br/>(git)"] --> rules_canonicalize
    rules_canonicalize --> clusters["processed/canonical_clusters.parquet<br/>processed/saturation_curve.parquet"]
    rules_canonicalize --> split_queue["review/rules/split_review_queue.jsonl"]
    split_queue -. "human answers" .-> split_decisions
    candidate_pairs --> rules_presort
    entailment_queue --> rules_presort
    rules_parquet --> rules_presort
    entailment_decisions --> rules_presort
    judge -.-> rules_presort
    rules_presort --> sorted_queue["review/rules/entailment_sorted_review_queue.jsonl<br/>(the queue to open)"]
    rules_presort --> presort_metrics["processed/presort_metrics.json"]
    rules_presort --> pair_cache["labeling/cache/rule_pair_calls.jsonl<br/>(persisted call cache)"]
    sorted_queue -. "human answers" .-> entailment_decisions

    raw_dataset["fvdfs41/Discord-Unveiled<br/>(Hugging Face, pinned revision, selected server files)"] --> messages_ingest
    messages_ingest --> raw_dir["messages/raw/ (downloaded files, ingest only)"]
    messages_ingest --> raw_messages["messages/raw_messages.parquet<br/>messages/ingest_report.json"]
    raw_messages --> messages_build
    messages_build --> messages_out["messages/messages.parquet<br/>messages/messages_manifest.json<br/>messages/translation_calibration.jsonl"]

    rules_parquet --> pairs_build
    clusters --> pairs_build
    messages_out --> pairs_build
    commands_out --> pairs_build
    commands_out --> split_invariants
    raw_messages --> pairs_build
    pairs_build --> pairs_out["pairs/pairs.parquet<br/>pairs/ruleset_partitions.parquet<br/>pairs/message_partitions.parquet<br/>pairs/pairs_manifest.json"]
    pairs_out --> split_invariants
    messages_out --> split_invariants
    clusters --> split_invariants
    split_invariants --> report["pairs/split_invariants_report.json"]

    messages_out --> messages_commands
    judge["local judge (vLLM, judge profile)"] -.-> messages_commands
    messages_commands --> commands_out["labeling/commands/command_flags.parquet<br/>command_manifest.json<br/>command_sample.jsonl"]
    messages_commands --> call_cache["labeling/cache/command_calls.jsonl<br/>(persisted call cache)"]

    power_params["params.yaml: power, evaluation.channel_level<br/>(no data)"] --> power_simulation
    power_simulation --> power_out["power/power_report.json<br/>power/metrics.json"]
```

The `processed/`, `messages/`, `raw/` and `pairs/` directories are under `data/`
(`rules.output_dir`, `messages.output_dir`, `messages.raw_dir`, `pairing.output_dir`,
`labeling.output_dir`, `labeling.cache_dir`). The `review/rules/` directory is git-tracked
(`rules.review_dir`). The queues in it are DVC outputs, and git ignores them.

## Stages

Every stage runs as `python -m banhammer.stages.<name>` from the repository root. The
"Waits on" column names the human step that must finish before the stage can do its job.

| Stage | Command | Reads | Writes | Waits on |
|---|---|---|---|---|
| `rules_atomize` | `python -m banhammer.stages.rules_atomize` | `rulesets/*.yaml`; `rules.output_dir`, `rules.rulesets_dir` | `rules.parquet`, `rulesets.parquet` | Curators writing the rulesets into `rulesets/` |
| `rules_candidates` | `python -m banhammer.stages.rules_candidates` | `rules.parquet`, `rulesets.parquet`, `entailment_decisions.jsonl` (pairs it already holds are left out of the queue); LaBSE and the NLI model; `embedder.*`, `rules.*` (search, NLI, thresholds), `core.seed` | `candidate_pairs.parquet`, `entailment_review_queue.jsonl` | Nothing, but its queue is the input of the next human step |
| `rules_presort` | `python -m banhammer.stages.rules_presort` | `rules.parquet`, `rulesets.parquet`, `candidate_pairs.parquet`, `entailment_review_queue.jsonl`, `entailment_decisions.jsonl`; `judge.model`, `judge.revision`, `labeling.judge_url`, `labeling.cache_dir`, `labeling.timeout`, `labeling.max_attempts`, `labeling.retry_delay`, `presort.*`, `rules.output_dir`, `rules.review_dir`; `VLLM_API_KEY` from the environment | `entailment_sorted_review_queue.jsonl` (the same pairs, best first, with `p_same`), `presort_metrics.json` (counts, calls and the validation on the earlier decisions), and the persisted call cache `rule_pair_calls.jsonl` (restored by `dvc pull`) | The judge profile up on the GPU box (D27), unless every answer is in the call cache. It ranks and annotates only; no stage reads its output, and `rules_canonicalize` does not depend on it. A normal stage: `uv run dvc repro` runs it, and when the judge is down, `uv run dvc repro rules_canonicalize` (or a later target such as `split_invariants`) skips it because nothing depends on it. About 2 calls per queued pair and per earlier decision; see [labeling](../labeling/README.md#the-entailment-presort) |
| `rules_canonicalize` | `python -m banhammer.stages.rules_canonicalize` | `rules.parquet`, `rulesets.parquet`, `candidate_pairs.parquet`, `entailment_decisions.jsonl`, `split_decisions.jsonl`; `rules.diameter_max`, `rules.saturation_step`, `embedder.*`, `core.seed` | `canonical_clusters.parquet`, `saturation_curve.parquet`, `split_review_queue.jsonl` | Answers to `entailment_review_queue.jsonl`, then to `split_review_queue.jsonl`. It fails with `ReviewPendingError` while a pair or flagged cluster has no answer |
| `messages_ingest` | `python -m banhammer.stages.messages_ingest` | `messages.source.*` (repo, pinned revision, licence, server selection), `messages.raw_dir`, `messages.output_dir`, `core.seed` | `raw_messages.parquet`, `ingest_report.json`, the downloaded files in `messages/raw/` | Nothing; about 16 GB of free disk for the default selection |
| `messages_build` | `python -m banhammer.stages.messages_build` | `raw_messages.parquet`, `ingest_report.json`; `messages.source.*`, `messages.output_dir`, `messages.*` (language, dedup, calibration, sampling), `embedder.*`, `core.seed` | `messages.parquet`, `messages_manifest.json`, `translation_calibration.jsonl` | Nothing in code. The thresholds `translation_threshold` (D13) and `confidence` (D19) are provisional and await hand-checked samples |
| `pairs_build` | `python -m banhammer.stages.pairs_build` | `messages.parquet`, `raw_messages.parquet`, `rulesets.parquet`, `canonical_clusters.parquet`, `command_flags.parquet` (its `command_only` messages are never paired); `pairing.*` (output directory, folds, hold-out, pinned hold-out, quota, repair tries, placement tolerance), `messages.output_dir`, `labeling.output_dir`, `rules.output_dir`, `core.seed` | `pairs.parquet`, `ruleset_partitions.parquet`, `message_partitions.parquet`, `pairs_manifest.json` | Both branches. Reads the 15 million raw messages only for the parents of the paired messages |
| `split_invariants` | `python -m banhammer.stages.split_invariants` | The three tables of `pairs_build`, `messages.parquet`, `rulesets.parquet`, `canonical_clusters.parquet`, `command_flags.parquet`, the suite `tests/stages/test_split_invariants.py`, `conftest.py`, `pyproject.toml`; `pairing.fold_size_tolerance`, `pairing.holdout_share_tolerance`, `pairing.holdout.*`, `pairing.n_folds`, `pairing.messages_per_ruleset`, the three directories | `split_invariants_report.json` | Nothing. It fails when any invariant is broken or skipped, and writes no report then; S4 must list the report in its deps |
| `messages_commands` | `python -m banhammer.stages.messages_commands` | `messages.parquet`; `judge.model`, `judge.revision`, `labeling.*`, `messages.output_dir`, `core.seed`; `VLLM_API_KEY` from the environment | `command_flags.parquet`, `command_manifest.json`, `command_sample.jsonl` (contains message text), and the persisted call cache `command_calls.jsonl` (restored by `dvc pull`, private) | The judge profile up on the GPU box (D27), unless every candidate is already in the call cache; see [labeling](../labeling/README.md#running-the-stage) |
| `power_simulation` | `python -m banhammer.stages.power_simulation` | `power.*` (output directory, seed, alpha, target power, simulations, bootstrap size, base design, effects, correlation, grid), `evaluation.channel_level`; no data | `power_report.json`, and `metrics.json` (a DVC metrics file written through DVCLive) | Nothing. Synthetic data only; see [the power simulation](#the-power-simulation) |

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
  generators from `core.seed` and picks the device. `rules_atomize` only calls `start_stage`;
  `messages_ingest` also only calls it, and reads `core.seed` for the draw of the server files.

## The power simulation

`power_simulation` is the one stage that reads no data: it answers whether the planned study size
(`power.design`: 1,500 pairs over 5 rulesets, 2 of them held out, D38) can detect the effects the
proposal plans to claim (proposal 7.7), at `power.alpha` and `power.target_power`. It draws
synthetic pairs from a hierarchical model and decides "detected" with the same `ClusterBootstrap`
the real analysis will run. The model, its parameters and the choices are in the
[evaluation README](../evaluation/README.md#the-power-simulation).

The default grid is small enough for a Pi: the base design and a sweep of each of four factors
(pairs per ruleset, held-out rulesets, seen rulesets, contrast pairs), 100 simulated studies of
200 bootstrap draws each. It takes about 90 seconds on one desktop core. For a final answer edit
the `power` section of `params.yaml` and run `uv run dvc repro power_simulation`: raise
`n_simulations` (1,000 makes the Monte Carlo error of a power about 0.015 at most) and
`n_bootstrap` (500), and widen the `grid` lists (for example `heldout_rulesets: [2, 4, 8, 12, 16, 24, 32]`).
The cost grows with the number of simulations, the bootstrap draws and the size of each design.
`metrics.json`, written through DVCLive, holds the power of each claim at the base design for DVC to track across
experiments (`dvc metrics show`, `dvc exp show`).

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
`train` profile, and stop the `judge` profile first (D27). `messages_commands` and `rules_presort` are the stages that
call the judge; start the `judge` profile first (and stop it afterwards), and run the stage on the
host with `uv run --env-file .env`, because the `work` container hides `.env`. `pairs_build` and
`split_invariants` depend on its flags, so `dvc repro pairs_build` reruns `messages_commands` when
that is out of date, and then needs the judge unless the call cache is warm.

## What blocks a run today

- **Few rulesets.** `rulesets/` holds five rulesets (two English, three Spanish), enough to
  exercise the rules stages but far from the saturation point of proposal 4.2.
- **`messages_ingest` downloads about 16 GB on its first run.** It fetches `servers.json`, lists
  the file sizes of the pinned commit, draws the server files from `core.seed` and
  `messages.source.selection`, and downloads only those into `messages.raw_dir`. A changed
  selection leaves the earlier files in `raw_dir` (DVC persists it); they are ignored, not read.
  Both message stages refuse to run while `messages.source.revision` is the all-zero hash
  (`SourceSettings` rejects it at params load); the repository pins the real commit. The dataset
  is for research only and is never redistributed (see the
  [deviation](../../../docs/reviews/architecture/doc.md)).
- **Review answers are needed before canonicalize finishes.** The decision files are committed
  empty, so every entailment and split review is pending until someone answers it.
- **First run downloads models.** `rules_candidates` loads the NLI model and LaBSE, and `rules_canonicalize`
  and `messages_build` load LaBSE. Each model is pinned by revision. The machine
  needs network access once, and the Hugging Face cache keeps the files afterwards.

## Not built yet

The pipeline stops at the pairs, their split invariants and the command filter, plus the power
simulation, which reads no data. Stages for S4 (labeling pairs with the judge cascade; only its
judge client, call cache and the command filter exist), S5 (classifier training), S6 (policy engine)
and S7 (evaluating predictions: the library exists, the stage does not) do not exist.
The workstreams table in [docs/workstreams.md](../../../docs/workstreams.md) gives
their order.

## See also

- [rules](../rules/README.md): the atomize, candidate and canonicalize logic, and the review loop.
- [messages](../messages/README.md): the ingest and build logic, and the privacy rules for message text.
- [pairing](../pairing/README.md): how pairs and folds are built, and the split invariants.
- [labeling](../labeling/README.md): the judge client, the call cache and budget stop, the bot-command filter and the entailment presort.
- [evaluation](../evaluation/README.md): the metrics, the cluster bootstrap and the power simulation.
- [core](../core/README.md): `Seeder`, `ParamsFile`, `StageParams` and `select_device`.
- [embeddings](../embeddings/README.md): the LaBSE embedder and the exact neighbour search.
- [docs/rules.md](../../../docs/rules.md): the ruleset YAML format and the review file formats.
- [docs/docker.md](../../../docs/docker.md): the `work` and `judge` profiles.
