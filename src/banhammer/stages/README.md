# stages

`stages` holds the entry points of the DVC pipeline. Each module is one stage in `dvc.yaml`:
it reads its `params.yaml` sections, builds the classes of the pipeline subpackages, runs them,
and writes the files that DVC tracks. The logic lives in `rules/`, `messages/`, `pairing/`, `labeling/`,
`training_data/` and `evaluation/`; this package only wires it to the parameters and the file system.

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
Discord dataset into the message pool, and the command filter reads that pool. `pairs_build` pairs the two and assigns the 5 outer folds (D42)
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
    messages_commands --> commands_out["labeling/commands/command_flags.parquet<br/>command_manifest.json<br/>command_sample.jsonl<br/>command_texts.parquet"]
    messages_commands --> call_cache["labeling/cache/command_calls.jsonl<br/>(persisted call cache)"]

    enriched_out["enriched/messages.parquet, pairs.parquet<br/>pair_sampling.parquet<br/>enrichment_invariants_report.json<br/>(enrichment_build and enrichment_invariants, D44)"]
    mined_commands_out["mining_commands/command_texts.parquet<br/>(enrichment_commands, D44)"]
    enriched_out --> labeling_stage1
    commands_out --> labeling_stage1
    mined_commands_out --> labeling_stage1
    rules_parquet --> labeling_stage1
    judge -.-> labeling_stage1
    labeling_stage1 --> stage1_out["labeling/stage1/stage1_labels.parquet<br/>stage1_metrics.json"]
    labeling_stage1 --> verdict_cache["labeling/cache/verdict_calls.jsonl<br/>(persisted call cache)"]
    stage1_out --> labeling_stepb
    pairs_out --> labeling_stepb
    openrouter["OpenRouter (hosted lead and second model)"] -.-> labeling_stepb
    labeling_stepb --> stepb_out["labeling/stepb/stepb_labels.parquet<br/>stepb_spot_check.jsonl<br/>stepb_labelling_metrics.json"]
    labeling_stepb --> stepb_ledger["labeling/cache/stepb_bakeoff_calls.jsonl<br/>(persisted dollar ledger, uncached)"]
    stepb_out --> training_data_build
    rules_parquet --> labeling_synthetic_check
    synthetic_in["data/synthetic/synthetic_examples.jsonl<br/>(owner's file, private, DVC-tracked)"] --> labeling_synthetic_check
    openrouter -.-> labeling_synthetic_check
    labeling_synthetic_check --> synthetic_out["labeling/synthetic_check/synthetic_kept.jsonl<br/>synthetic_dropped.jsonl<br/>synthetic_check_metrics.json"]
    synthetic_out --> training_data_build
    enriched_out --> training_data_build
    dev_labels["review/messages/dev_draw.jsonl<br/>dev_human_labels.jsonl (tracked)"] --> training_data_build
    training_data_build --> training_out["training.data_dir/training_examples.jsonl<br/>training_rulesets.jsonl<br/>training_data_report.json"]
    stage1_out --> labeling_dev_export
    enriched_out --> labeling_dev_export
    commands_out --> labeling_dev_export
    mined_commands_out --> labeling_dev_export
    labeling_dev_export --> dev_out["review/messages/pilot/dev/dev_export.jsonl<br/>dev_ids.jsonl (git-ignored directory)<br/>review/messages/dev_draw.jsonl (tracked)"]
    dev_out --> labeling_hit_bakeoff
    enriched_out --> labeling_hit_bakeoff
    commands_out --> labeling_hit_bakeoff
    mined_commands_out --> labeling_hit_bakeoff
    rules_parquet --> labeling_hit_bakeoff
    judge -.-> labeling_hit_bakeoff
    labeling_hit_bakeoff --> bakeoff_out["labeling/hit_bakeoff/hit_bakeoff_variant_model.json<br/>labeling/cache/hit_bakeoff_calls.jsonl"]
    dev_out --> labeling_pilot_export
    stage1_out --> labeling_pilot_export
    enriched_out --> labeling_pilot_export
    commands_out --> labeling_pilot_export
    mined_commands_out --> labeling_pilot_export
    labeling_pilot_export --> pilot_out["review/messages/pilot/pilot_export.jsonl<br/>pilot_strata.jsonl, pilot_dev_ids.jsonl<br/>(git-ignored directory)"]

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
| `pairs_build` | `python -m banhammer.stages.pairs_build` | `messages.parquet`, `raw_messages.parquet`, `rulesets.parquet`, `command_flags.parquet` (its `command_only` messages are never paired); `pairing.*` (output directory, outer folds, quota and held-out quota, placement tolerance), `messages.output_dir`, `labeling.output_dir`, `rules.output_dir`, `core.seed` | `pairs.parquet`, `ruleset_partitions.parquet`, `message_partitions.parquet`, `pairs_manifest.json` | Both branches. Reads the 15 million raw messages only for the parents of the paired messages |
| `split_invariants` | `python -m banhammer.stages.split_invariants` | The three tables of `pairs_build`, `messages.parquet`, `rulesets.parquet`, `command_flags.parquet`, the suite `tests/stages/test_split_invariants.py`, `conftest.py`, `pyproject.toml`; `pairing.fold_size_tolerance`, `pairing.fold_language_share_tolerance`, `pairing.outer_folds`, `pairing.messages_per_ruleset`, the three directories | `split_invariants_report.json` | Nothing. It fails when any invariant is broken or skipped, and writes no report then; S4 must list the report in its deps |
| `messages_commands` | `python -m banhammer.stages.messages_commands` | `messages.parquet`; `judge.model`, `judge.revision`, `labeling.*`, `messages.output_dir`, `core.seed`; `VLLM_API_KEY` from the environment | `command_flags.parquet`, `command_manifest.json`, `command_sample.jsonl` (contains message text), `command_texts.parquet` (the kept commands without their bot invocation, contains message text), and the persisted call cache `command_calls.jsonl` (restored by `dvc pull`, private) | The judge profile up on the GPU box (D27), unless every candidate is already in the call cache; see [labeling](../labeling/README.md#running-the-stage) |
| `labeling_stage1` | `python -m banhammer.stages.labeling_stage1` | `pairs.parquet` and `messages.parquet` of the enriched pool (`enrichment.output_dir`, D44), `enrichment_invariants_report.json` (the suite must have passed), `command_texts.parquet` of the frozen pool (`labeling.output_dir`) and of the mined messages (`enrichment.commands_dir`), `rules.parquet`, `rulesets.parquet`, `prompts/verdict_examples.json`; `judge.model`, `judge.revision`, `labeling.*` (the call keys, the two unanswered limits and the output directory), `stage1.*` (including `max_calls`, the budget of the verdict prompt, and `allow_placeholder_examples`), `policy.crisis_rule_ids`, `enrichment.output_dir`, `enrichment.commands_dir`, `rules.output_dir`, `core.seed`; `VLLM_API_KEY` from the environment | `stage1_labels.parquet` (one row per pair: rule ids, verdict, severity, confidence, discretion, the prompt version, the model, the shuffle seed and `needs_stage2`), `stage1_metrics.json` (a DVC metrics file: counts, calls, the Stage-2 trigger rate overall, by language and by verdict, and the position-bias metric of the cited primary rule), and the persisted call cache `verdict_calls.jsonl` (private) | The judge profile up on the GPU box (D27), unless every pair is in the call cache; the tracked few-shot examples are synthetic and approved (the stage refuses a file marked as placeholders unless `stage1.allow_placeholder_examples` is true). The frozen pairs are in the call cache, so a run costs the calls of the new pairs only; see [labeling](../labeling/README.md#stage-1-the-verdict-of-every-pair) |
| `labeling_stepb` | `python -m banhammer.stages.labeling_stepb` | `stage1_labels.parquet`, `pairs.parquet` and `messages.parquet` of the enriched pool (D44), the two `command_texts.parquet`, `rules.parquet`, `rulesets.parquet`, `prompts/verdict_examples.json`; `stepb_labelling.*` (including the opt-in `send_pairs_to_openrouter`), `stepb_bakeoff.candidates` (the pins of the two models), `openrouter.*` (the endpoint, retries, the dollar cap and `start_new_ledger`), `stage1_metrics.json`, `judge.*` and `stage1.*` (the prompt the Stage-1 labels must have been made with), `labeling.*` (the cache directory, the command texts and the two unanswered limits), `policy.crisis_rule_ids`, `enrichment.output_dir`, `enrichment.commands_dir`, `rules.output_dir`, `core.seed`; `OPENROUTER_API_KEY` from the environment | `stepb_labels.parquet` (one row per pair: the lead model's verdict, severity and rule ids, the second model's, `agree` and the failure of each model), `stepb_spot_check.jsonl` (ids only: the disagreements, then a seeded sample of agreed pairs), `stepb_labelling_metrics.json` (a DVC metrics file: counts, agreement, failures, dollars, prompt-cache share) and the persisted, uncached dollar ledger `stepb_bakeoff_calls.jsonl` | The owner's opt-in (`stepb_labelling.send_pairs_to_openrouter` true), and a key in `.env` unless the ledger already holds every call. It spends money on a cold ledger, so run it alone with `dvc repro --single-item labeling_stepb`; see [labeling](../labeling/README.md#step-b-over-the-whole-pool-the-lead-model-and-a-second-opinion) |
| `labeling_synthetic_check` | `python -m banhammer.stages.labeling_synthetic_check` | The owner's `synthetic_examples.jsonl` (`synthetic_check.input_dir`, git-ignored, DVC-tracked by `synthetic_examples.jsonl.dvc`), `rules.parquet`, `rulesets.parquet`, `prompts/verdict_examples.json`; `synthetic_check.*` (including the opt-in `send_pairs_to_openrouter` and `example_limit`), `stepb_bakeoff.candidates`, `openrouter.*`, `stage1.*` (the prompt), `labeling.*` (the cache directory and the two unanswered limits), `policy.crisis_rule_ids`, `rules.output_dir`, `core.seed`; `OPENROUTER_API_KEY` from the environment | `synthetic_kept.jsonl` (the examples both hosted models confirmed, with message text, private), `synthetic_dropped.jsonl` (ids and reasons only), `synthetic_check_metrics.json` (a DVC metrics file: counts only), all 0600 in a 0700 directory | The owner's opt-in (`synthetic_check.send_pairs_to_openrouter` true), the ledger of `labeling_stepb` and a key in `.env` unless the ledger holds every call. **The ledger `stepb_bakeoff_calls.jsonl` is the one path this stage uses and `dvc.yaml` does not declare for it** (an owner-approved exception: it is the persisted out of `labeling_stepb`, and two stages cannot write one path). Run it alone with `dvc repro --single-item labeling_synthetic_check`; see [labeling](../labeling/README.md#the-panel-check-of-the-synthetic-examples) |
| `training_data_build` | `python -m banhammer.stages.training_data_build` | `pairs.parquet`, `pair_sampling.parquet`, `message_partitions.parquet`, `messages.parquet` and `enrichment_invariants_report.json` of the enriched pool (D44), the two `command_texts.parquet`, `rules.parquet`, `rulesets.parquet`, `stepb_labels.parquet`, `synthetic_kept.jsonl` (`synthetic_check.output_dir`, the synthetic examples the hosted panel kept, added as training-only rows), the tracked `dev_draw.jsonl` and `dev_human_labels.jsonl`; `enrichment.output_dir`, `enrichment.commands_dir`, `labeling.output_dir`, `rules.output_dir`, `stepb_labelling.output_dir`, `dev_export.draw_dir`, `training.data_dir` (no seed: the build is deterministic) | `training_examples.jsonl` and `training_rulesets.jsonl` (the `TrainingData` files `fold_main` reads, with message text, private), and `training_data_report.json` (a DVC metrics file: counts per verdict, fold, role, source and label origin, and what was left out by reason) | `labeling_stepb` has labelled the pool (a pair it did not label is left out and counted); no judge, GPU or network; see [training_data](../training_data/README.md) |
| `labeling_dev_export` | `python -m banhammer.stages.labeling_dev_export` | `stage1_labels.parquet`, `pairs.parquet` and `messages.parquet` of the enriched pool, the two `command_texts.parquet`, `rules.parquet`, `rulesets.parquet`; `dev_export.size`, `dev_export.draw_dir`, `pilot.review_dir`, `stage1.output_dir`, `labeling.output_dir`, `enrichment.output_dir`, `enrichment.commands_dir`, `rules.output_dir`, `core.seed` | `review/messages/pilot/dev/dev_export.jsonl` (the pairs the owner labels, no judge output, contains message text), and `dev_ids.jsonl` (ids and the half each came from), both git-ignored, `review/messages/dev_draw.jsonl` (the same ids, sorted, no half, git-tracked) and `dev_report.json` (counts) beside the Stage-1 labels | Nothing. Works on a partial Stage-1 run; the draw is frozen, never redrawn while the tracked `dev_draw.jsonl` exists (a lost or short private `dev_ids.jsonl` stops the run: `dvc pull`; a tracked file that is behind it is rewritten), and the outs are `persist: true` (the tracked one also `cache: false`); `labeling_pilot_export` waits for `dev_ids.jsonl` and leaves those pairs and their messages out. |
| `labeling_pilot_export` | `python -m banhammer.stages.labeling_pilot_export` | `stage1_labels.parquet`, `pairs.parquet`, `pair_sampling.parquet` and `messages.parquet` of the enriched pool, the two `command_texts.parquet`, `rules.parquet`, `rulesets.parquet`; `pilot.*`, `stage1.output_dir`, `labeling.output_dir`, `enrichment.output_dir`, `enrichment.commands_dir`, `rules.output_dir`, `core.seed` | `review/messages/pilot/pilot_export.jsonl` (the 200 items the annotator sees, no judge output, contains message text), `pilot_strata.jsonl` (hidden key: pair id, Stage-1 verdict, `source` and `inclusion_probability` of the pair; no text), `pilot_dev_ids.jsonl` (the held-back dev set, ids only), all three in a directory ignored by git (mode 0700, files 0600), and `pilot_report.json` (counts, with the classes that fall short of the minimum, the unanswered pairs left out and the training-only pairs, which are never drawn) | Nothing, and no judge. The annotator labels before seeing any of the judge's output (proposal 6.3) |
| `power_simulation` | `python -m banhammer.stages.power_simulation` | `power.*` (output directory, seed, alpha, target power, simulations, bootstrap size, base design, effects, correlation, grid), `evaluation.channel_level`; no data | `power_report.json`, and `metrics.json` (a DVC metrics file written through DVCLive) | Nothing. Synthetic data only; see [the power simulation](#the-power-simulation) |
| `evaluation_report` (not in `dvc.yaml` yet) | `python -m banhammer.stages.evaluation_report` | `canonical_clusters.parquet`, `ruleset_partitions.parquet`, the per-fold predictions `<predictions_dir>/<model>/fold_<k>/predictions.parquet` and, optionally, `pair_sampling.parquet`; `evaluation.*`, `evaluation_report.*`, `core.seed`, `rules.output_dir`, `pairing.output_dir` | `evaluation_report.json`, and `metrics.json` (DVCLive) | Nothing. Its inputs do not exist yet, so it is not registered; see [the evaluation report](../evaluation/README.md#the-evaluation-report) |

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
(pairs per ruleset, held-out rulesets, seen rulesets, contrast pairs; the seen sweep is empty for the
cross-validation design of D42), 100 simulated studies of 200 bootstrap draws each. It takes about
three minutes on one desktop core. For a final answer edit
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
`train` profile, and stop the `judge` profile first (D27). `messages_commands`, `rules_presort` and `labeling_stage1` are the stages that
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

The pipeline stops at the pairs, their split invariants, the command filter, the Stage-1 labelling
of the pairs with the pilot export, the Step-B labelling, the training data of the folds
(`training_data_build`) and the power simulation, which reads no data. Stages for the
rest of S4 (the Stage-2 clients, the cascade resolution of D29 and the calibration gate), S5
(the training of the classifier, whose input `training_data_build` now writes), S6 (policy engine)
and S7's registration in `dvc.yaml` do not exist: the S7 report is `evaluation_report`, built and
tested on synthetic predictions but not registered, because the predictions it reads do not exist.
`evaluation_synthetic` is a by-hand tool, not a stage: it writes a synthetic study to run the
report on. `labeling_stepb_bakeoff` is a by-hand stage that spends money on hosted calls (the
Step-B comparison of D43, `src/banhammer/labeling/README.md`), so `dvc repro` must never run it.
All three are exempt from the pipeline test (`NOT_IN_THE_PIPELINE`).
The workstreams table in [docs/workstreams.md](../../../docs/workstreams.md) gives
their order.

## Enrichment stages (D44)

`enrichment_mine`, `enrichment_commands`, `enrichment_external`, `enrichment_build` and
`enrichment_invariants` add mined and external messages to the frozen pool; the order, the judge
each one needs, the pins and the runbook (never a bare `dvc repro` on the branch that adds them)
are in [docs/enrichment.md](../../../docs/enrichment.md). `labeling_pilot_export` and
`labeling_dev_export` screen the pairs of the enriched pool with the same guard. `labeling_stage1`,
`labeling_dev_export`, `labeling_pilot_export` and `labeling_hit_bakeoff` read the enriched pool
(`enrichment.output_dir`) and the stripped commands of both pools.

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
