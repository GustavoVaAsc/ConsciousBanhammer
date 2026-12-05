# AGENTS.md

Rules for every agent and every human writing code in this repository. They are binding: a change that breaks one is not finished. Read-only reviewers report violations; they do not edit.

## Project

Rule-conditioned graduated content moderation in Spanish and English. Given a community ruleset and a message (plus its parent), a classifier returns a verdict V0–V3, an ordinal severity 0–3 and the cited rule. A deterministic policy engine turns that into a sanction.

Sources of truth, in order:

1. `docs/reviews/architecture/doc.md`: architecture decisions D1–D43 and the deviations from the proposal.
2. `docs/117002029_NLP_PropuestaProyecto.pdf`: the project proposal.
3. This file: how code is written.

If code and a decision disagree, stop and raise it. Do not quietly pick one.

## Commands

Python 3.12, managed with uv. These are the target commands; they work once `pyproject.toml` exists.

| Purpose | Command |
|---|---|
| Install (Pi) | `uv sync --locked` |
| Install (GPU box, inside the `work` container) | `uv sync --locked --extra gpu` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Type check | `uv run mypy src` (authoritative run: the `work` container, see H8) |
| Import contracts | `uv run lint-imports` |
| Unit tests, any machine | `uv run pytest -m "not gpu and not integration"` |
| Unit + GPU tests, GPU box | `uv run pytest -m "not integration"` |
| Integration tests (real backends, may spend API budget) | `uv run pytest -m integration`, only when asked |
| Synthetic study for the evaluation report (by hand, not a DVC stage; synthetic data only, no real message; needs a `params.yaml` with the `evaluation` and `evaluation_synthetic` sections in the working directory) | `uv run --project <repository> python -m banhammer.stages.evaluation_synthetic` writes `data/evaluation_synthetic/` (predictions of three synthetic models in the five D42 folds, the sampling table, the side tables and a `params.yaml`) |
| The S7 evaluation report of the per-fold test predictions of the configured models (not in `dvc.yaml` until the predictions of S5 exist; run it on the synthetic study from its directory; importance-weighted when `evaluation_report.sampling_dir` is set, D44; about 40 s for the synthetic study; `src/banhammer/evaluation/README.md`, "The evaluation report") | `uv run python -m banhammer.stages.evaluation_report`; writes `evaluation_report.json` and the DVCLive `metrics.json` to `evaluation_report.output_dir` |
| Pipeline | `uv run dvc repro` / `uv run dvc exp run` (`dvc exp run` on the host only: `.git` is read-only in `work`). Stages of the pipeline are the modules of `src/banhammer/stages/`; `uv run dvc repro <stage>` runs one with its dependencies |
| One stage by hand | `uv run python -m banhammer.stages.<stage>` from the repository root, outside DVC. `messages_ingest` draws a seeded selection of server files of `fvdfs41/Discord-Unveiled` (`messages.source.selection`, about 16 GB by default) and downloads only those, over plain HTTP (the stage disables Xet itself, so `hf_xet` leaves no chunk cache outside `raw_dir`), at the commit pinned in `params.yaml` into `raw_dir/<revision>`; it refuses to run while `messages.source.revision` is the all-zero placeholder |
| Bot-command filter of the message pool; it also writes `command_texts.parquet`, the kept commands without their bot invocation, which Stage 1 and the exports read (judge must be up, serving Qwen2.5-7B-Instruct-AWQ, `judge_7b`: `docker compose --profile judge up -d --wait --wait-timeout 1500`; a warm call cache needs no judge) | `uv run --env-file .env dvc repro messages_commands`, or by hand `uv run --env-file .env python -m banhammer.stages.messages_commands` (`VLLM_API_KEY` comes from `.env`, H14) |
| Stage-1 verdict of every pair of the enriched pool (D44: `enrichment.output_dir`, the frozen pairs first and unchanged, so their calls are in the call cache and only the new pairs reach the judge; the stripped bot commands are read from `labeling.output_dir` and `enrichment.commands_dir`; it waits for `enrichment_invariants`) by the judge (two-step prompt `verdict-v3`, D43, Verdict Standard v0.2: a yes or no hit detector per rule, then a verdict on the hit rules; judge must be up, serving Qwen3.5-9B FP8 non-thinking, `judge`, with `docker compose -f compose.yaml -f compose.judge-9b.yaml --profile judge up -d --wait --wait-timeout 1500` after `docker compose --profile judge down` if the 7B runs; threshold `stage1.hit_threshold` 0.1, `stage1.concurrency` 16; a warm call cache needs no judge; the 8,400 frozen pairs x 14.5 rules of Step A are about 130,000 calls and already in the cache, the 4,508 new tested pairs and the 330 training-only ones (which it labels too) add about 70,000 hit calls and at most 4,838 verdict calls, or the `stage1.pair_limit` subset of a partial run; the few-shot examples of `prompts/verdict_examples.json` are synthetic and approved; a file marked as placeholders is refused unless `stage1.allow_placeholder_examples` is true for a smoke run; budget `stage1.max_calls`, 215,000: it counts the cache lines of the model, revision and prompt version, the frozen ones included) and the Stage-2 trigger | `uv run --env-file .env dvc repro --single-item labeling_stage1`, or by hand `uv run --env-file .env python -m banhammer.stages.labeling_stage1` (`VLLM_API_KEY` from `.env`, H14); writes `stage1_labels.parquet` and the metrics file `stage1_metrics.json` |
| The owner's dev draw (D43): about 100 unique pairs from what Stage 1 has labelled of the enriched pool (D44; the frozen draw is all frozen pairs and is kept, and a pair of a training-only message is never drawn), so it works after a partial run, half uniformly at random and half from pairs with a hit of the detector (no judge needed; `dev_export.size`; the draw is frozen, so a rerun keeps the pairs already drawn and adds only a shortfall; it writes to `review/messages/pilot/dev/`, git-ignored, and records the ids, sorted and without the halves, in the git-tracked `review/messages/dev_draw.jsonl` (`dev_export.draw_dir`), and never redraws while it exists (a lost private `dev_ids.jsonl`, which holds the hidden halves, stops the run: restore it with `dvc pull`); the pilot export leaves these pairs and their messages out and fails without them unless `pilot.require_dev_draw` is false) | `uv run dvc repro --single-item labeling_dev_export`, or by hand `uv run python -m banhammer.stages.labeling_dev_export` |
| Step-A bake-off (D43): the hit detector alone, for the variant `hit_bakeoff.hit_variant` (`plain` or `evidence`; Stage 1 has its own `stage1.hit_variant`, which stays `plain`) and the judge model of the `judge` section (Qwen3.5-9B, served as for `labeling_stage1`), on the owner's labelled dev pairs, read from the enriched pool (`review/messages/dev_human_labels.jsonl`, the last record of a pair wins, skipped left out); judge must be up, a warm call cache needs no judge; own call cache `hit_bakeoff_calls.jsonl` and budget `hit_bakeoff.max_calls`; writes no Stage-1 label; the report `hit_bakeoff_<variant>_<model>_<prompt hash>.json` in `hit_bakeoff.output_dir` holds ids and counts only; the evidence variant's call cache holds quotes of message text, so it is private. The 9B is served with `docker compose -f compose.yaml -f compose.judge-9b.yaml --profile judge up -d --wait --wait-timeout 1500` (`src/banhammer/labeling/README.md`, which also gives the order of stages and the swap) | `uv run --env-file .env dvc repro --single-item labeling_hit_bakeoff`, or by hand `uv run --env-file .env python -m banhammer.stages.labeling_hit_bakeoff` |
| Step-B comparison (D43, by hand, never a DVC stage, because a rerun spends money): the verdict step of `verdict-v3` on the hit rules, by the one hosted candidate `stepb_bakeoff.candidate` through OpenRouter, scored on the owner's labelled dev pairs (`review/messages/dev_human_labels.jsonl`, the last record of a pair wins, skipped left out). Step A is only read from the warm call cache `hit_bakeoff_calls.jsonl` (the local Qwen3.5-9B, `stepb_bakeoff.hit_variant` at `stepb_bakeoff.hit_threshold`), so the local judge is never called and a missing answer stops the run with `CacheMissError`; run `labeling_hit_bakeoff` first if it does. Every request pins one provider (`stepb_bakeoff.candidates`: model, provider slug, provider display name, quantization, `pinned_on`, which stand in for a revision, a deviation from H16), forbids fallbacks, sends the pinned quantization, requires zero data retention, denies data collection, turns reasoning off (`reasoning: {effort: none}`) and refuses a reply whose `provider` is not the pinned `provider_name`; the key is `OPENROUTER_API_KEY` from `.env` (H14), and a run served entirely by the hosted call cache `stepb_bakeoff_calls.jsonl` needs none. Spending stops at `openrouter.max_cost_usd` ($30) over every run and model, before the call that could reach it (`openrouter.max_call_cost_usd` is the most one call may cost); the cost is the `usage.cost` OpenRouter reports, and a reply with no cost, a cost of zero or a cost above `max_call_cost_usd` is recorded (at the most one call may cost at least) and stops the run. `stepb_bakeoff_calls.jsonl` is the dollar ledger: never delete it (a deleted ledger makes the cap start from zero), it is per checkout (a second checkout or machine has its own, and its spending is not counted here), and it counts every reply at its reported cost plus a charge of `openrouter.max_call_cost_usd` for every call that failed, was refused or reported no cost, because such a call may still be billed. The credit limit of the OpenRouter key itself (the owner sets $15) is the backstop the code cannot replace. A labelled pair with no readable Step-A answer fails the run with a count. `stepb_bakeoff.pair_limit` N makes the run a smoke test of N pairs with a hit; null scores every labelled pair. The report `stepb_bakeoff_<model>_<provider>_<prompt hash>_<all or firstN>.json` in `stepb_bakeoff.output_dir` holds ids and counts only (accuracy, violation precision and recall, confusion matrix, rule agreement, refusals, calls, dollars and the provider's prompt-cache hits) | `uv run --env-file .env python -m banhammer.stages.labeling_stepb_bakeoff`; one candidate per run, so edit `stepb_bakeoff.candidate` (and `pair_limit`) in `params.yaml` between runs |
| Hosted Step-B labelling of the whole pool (D43; a DVC stage that sends private message text to OpenRouter and spends money on a cold ledger, so it is opt-in: it stops at once with `HostedLabellingNotApprovedError` unless `stepb_labelling.send_pairs_to_openrouter` is true (shipped false), and it is run alone, never inside a full `dvc repro`): for every pair with at least one hit, the lead model `stepb_labelling.lead_model` (Gemma 4 31B) gives the label (verdict, severity, cited rules) and `stepb_labelling.second_model` (Qwen4 35B) a second opinion, on the prompt `verdict-v3`, both through OpenRouter and each pinned to its own entry of `stepb_bakeoff.candidates` (never a pin of its own), with the zero-data-retention, provider-pin and provider-mismatch guarantees of the Step-B comparison above. Step A is never run: the hits of each pair are read from `stage1_labels.parquet` (the `hit_rules` column, already thresholded at `stage1.hit_threshold`; the stage also reads `stage1_metrics.json`, and a Stage-1 run whose recorded hit threshold, prompt hash, judge model or revision differ from this run's, or labels of another prompt hash, model or revision, are refused with `Stage1HitsError`), and a full run stops with `StepAIncompleteError` and a count when Stage 1 has no hits for a pair (never labelled, or left unanswered); a smoke run (`stepb_labelling.pair_limit` N) draws N pairs with a hit from those Stage 1 answered, and writes the same files holding only them. A pair with no hit is V0 from both models with no call. Both models go through the one dollar ledger `stepb_bakeoff_calls.jsonl` and one budget under `openrouter.max_cost_usd`, so this stage and the bake-off share one running total; `stepb_labelling.concurrency` (8) pairs are asked at once, one per thread, lead then second for each, and every call reserves `openrouter.max_call_cost_usd` from the budget before it is sent, so the cap holds over the calls in flight, and a reply that stops the run, a `JudgeUnavailableError` (bad key, no credit) or a refused reservation halts the budget so no later attempt starts (when the run stops no new pair starts, at most `concurrency` pairs are in flight, the calls in flight reach the ledger, then the error is raised; the files do not depend on the order the calls finish in); a failed call is retried after a full-jitter backoff from a seeded stream (`openrouter.retry_delay`, `openrouter.retry_max_delay`), a `Retry-After` is obeyed up to `openrouter.retry_after_max`, a 429 holds back that model's other attempts, and two askers of the same request are one call; a second run is served by the ledger at $0 and needs no key. A pair the lead refuses or fails keeps its row with no final label and its reason (`lead_failure`), never a pass; a second opinion that fails is marked in `second_failure`; `UnansweredGuard` stops a run whose lead or second model fails too many (`labeling.max_consecutive_invalid`, `labeling.max_invalid_share`). Nothing is written when the run stops. Writes, to `stepb_labelling.output_dir`, `stepb_labels.parquet` (pandera schema `StepBLabelsSchema`: `verdict`, `severity`, `rule_ids` are the lead's, `second_*` the second model's, `agree` the same verdict, the failure of each model), `stepb_spot_check.jsonl` (ids only, in four groups: the verdict disagreements, the widest gap first; the pairs with the same verdict but another severity or cited rules; the pairs the lead left unlabelled; then `stepb_labelling.agreed_sample_size` pairs agreed in verdict, severity and rules, drawn by seed), in a 0700 directory and the DVC metrics file `stepb_labelling_metrics.json` (counts per verdict, agreement rate, failures per model, dollars, prompt-cache share; counts only, never message text). The ledger is an uncached, persisted out of the stage, so DVC never restores an older copy over it, and for the same reason a fresh clone or a temporary DVC workspace has none: both this stage and the bake-off stop with `LedgerMissingError` when it does not exist unless `openrouter.start_new_ledger` is true (shipped false; it works once, a run with it true stops with `LedgerExistsError` when the ledger exists, and an existing ledger is opened without `O_CREAT`, `CallCache(path, create=False)`), because a new file restarts the cap at $0; the cap holds over one workspace's ledger, and the prepaid OpenRouter credit (no auto top-up) is the hard backstop; about 8,400 pairs, a few thousand with a hit, cost about $4 at about $0.0003 a call per model | `uv run --env-file .env dvc repro --single-item labeling_stepb`, or by hand `uv run --env-file .env python -m banhammer.stages.labeling_stepb` (`OPENROUTER_API_KEY` from `.env`, H14); set `stepb_labelling.send_pairs_to_openrouter` to true, and `stepb_labelling.pair_limit` to 5 for the first live smoke run |
| Panel check of the owner's synthetic V2 and V3 examples (D43; a DVC stage that sends private synthetic text, slurs and threats included, to OpenRouter and spends money on a cold ledger, so it is opt-in like `labeling_stepb`: it stops at once with `HostedLabellingNotApprovedError` unless `synthetic_check.send_pairs_to_openrouter` is true (shipped false), and it is run alone, never inside a full `dvc repro`): reads `synthetic_examples.jsonl` of `synthetic_check.input_dir` (git-ignored and DVC-tracked, never committed: one `SyntheticExample` per line with `example_id`, `ruleset_file`, `rule_id`, `target_verdict`, `target_severity`, `language`, `parent` or null, `message`, `rationale`; the file is refused with `SyntheticExampleError` and counts, never text, for a line that is not a valid example, a repeated id, a V0 or off-grid label, a ruleset or rule that is not in the rule corpus), applies the screen of `SyntheticScreen` before any call: an example the minors guard (`MinorSexualGuard`, D44) flags in its message or parent is `minor_excluded`, and one whose text holds a chat-template marker (`CHAT_TEMPLATE_MARKERS`) or a rule id of its own ruleset is `suspected_injection`; neither is ever sent, both are counted by id in the metrics and listed in `synthetic_dropped.jsonl`, and verdict tokens or JSON keys in a message are not filtered; then asks `synthetic_check.lead_model` (Gemma 4 31B) and `synthetic_check.second_model` (Qwen4 35B), both ids of `stepb_bakeoff.candidates`, through `StepBPanel` on the Step-B prompt `verdict-v3` with every rule of the example's ruleset presented as a hit (`SyntheticScope`: a `HitReading` of `p_yes` 1 per rule, so the models choose the rule themselves; Step A is never run and the prompt is not forked), and keeps an example only when both models give its `target_verdict` and cite its `rule_id` among their cited rules; the severity of the models is not compared or used, a kept example keeps its own `target_severity`. Both models go through the call cache and dollar ledger `stepb_bakeoff_calls.jsonl` of `labeling_stepb` (an owner-approved exception to declaring every path (H16): not declared in this stage's `dvc.yaml` entry, because it is the persisted out of `labeling_stepb` and two stages cannot write one path), so the one cap `openrouter.max_cost_usd` covers both and a rerun costs nothing; `synthetic_check.concurrency` (8) examples are asked at once, with the guards, the retries and the ledger rules of `labeling_stepb` (`LedgerMissingError`, `openrouter.start_new_ledger`, `UnansweredGuard`); about 1,096 examples x 2 models; `synthetic_check.example_limit` N (shipped null = all) checks only the first N examples of the file, in file order, and the kept file then holds only those (the metrics record the limit). Nothing is written when the run stops. Writes, through `PrivateDirectory` (a 0700 directory chmod on every write, 0600 files, a link refused), to `synthetic_check.output_dir`: `synthetic_kept.jsonl` (the kept examples as read, with message text, private DVC data), `synthetic_dropped.jsonl` (ids and the reason screened out or each model's outcome only) and the DVC metrics file `synthetic_check_metrics.json` (kept, screened out and dropped overall, per language and per target verdict, by reason `minor_excluded`, `suspected_injection`, `no_answer`, `verdict_mismatch`, `rule_mismatch`; each model's outcomes, the agreement of the two models, failures and dollars; counts only, never message text); `training_data_build` reads the kept file | `uv run --env-file .env dvc repro --single-item labeling_synthetic_check`, or by hand `uv run --env-file .env python -m banhammer.stages.labeling_synthetic_check` (`OPENROUTER_API_KEY` from `.env`, H14); set `synthetic_check.send_pairs_to_openrouter` to true |
| Export of the 200 pilot items stratified by the Stage-1 verdict, and the held-back dev set, drawn from the enriched pool (D44: the pairs of training-only messages, which have no test row, are never drawn and are counted as `training_only_excluded`; the hidden key `pilot_strata.jsonl` also records each item's `source` and `inclusion_probability` from `pair_sampling.parquet`, never shown to the annotator) (no judge needed; a pair whose message or parent the minors guard of `messages` flags is left out before the draw, so its replacement comes from the same verdict class, and is counted in the report as `minor_excluded`, D44; the dev export does the same, and a flagged pair of the frozen dev draw keeps its records but is left out of the items and counted as `minor_withheld`; the export has no judge output and holds message text, so the directory `review/messages/pilot/` is git-ignored whole; the pairs of the owner's dev draw are left out) | `uv run dvc repro --single-item labeling_pilot_export`, or by hand `uv run python -m banhammer.stages.labeling_pilot_export` |
| Presort of the entailment review queue by the judge (judge must be up, serving Qwen2.5-7B-Instruct-AWQ, `judge_7b`; a warm call cache needs no judge); it ranks and annotates only | `uv run --env-file .env dvc repro --single-item rules_presort`, or by hand `uv run --env-file .env python -m banhammer.stages.rules_presort`; about 2 calls per queued pair and per earlier decision (`VLLM_API_KEY` from `.env`, H14) |
| Enrichment of the message pool with rare positives (D44, `docs/enrichment.md`): mine the raw Discord messages, filter the mined commands, draw the external sets, build the enriched pool on top of the frozen one, check it. They fail until the pins of `mining` and `external` in `params.yaml` are set, so run them one at a time; `enrichment_commands` needs the 7B judge up and `VLLM_API_KEY` from `.env` | `uv run dvc repro --single-item enrichment_mine`, then `enrichment_commands` (`uv run --env-file .env dvc repro --single-item enrichment_commands`), `enrichment_external`, `enrichment_build`, `enrichment_invariants`; or by hand `uv run python -m banhammer.stages.<stage>`; writes `pair_sampling.parquet` (`pair_id`, `source`, `inclusion_probability`) and the enriched artifacts to `enrichment.output_dir` |
| Power simulation of the study size (synthetic data only; the default grid runs in about two minutes on a desktop CPU, a larger grid is a `params.yaml` edit of the `power` section) | `uv run dvc repro power_simulation`, or by hand `uv run python -m banhammer.stages.power_simulation`; writes `power_report.json` and, through DVCLive, the DVC metrics file `metrics.json` to `power.output_dir` |
| Throughput benchmark of one encoder (D25, D26): a fixed number of training steps on synthetic inputs with the length distribution of `benchmark.lengths`, fp32 master weights with bf16 autocast and SDPA; reports sequences per second and peak CUDA memory. GPU box only, by hand, and only once the judge is down (D27); refuses an encoder whose revision in `benchmark.encoders` is still the all-zero placeholder | `docker compose --profile train run --rm work python -m banhammer.models.throughput_main <model id>`, one run per encoder; writes `throughput_<id>.json` to `benchmark.output_dir`. Not a DVC stage; `src/banhammer/models/README.md` has the full procedure |
| Hand labelling of message pairs in a local Gradio app (D23 amended 2026-12-03; not a DVC stage; serves on `127.0.0.1` only behind a per-run login, with a `Host` and `Origin` check, no share link, no analytics; reads a `PilotItem` jsonl in place and appends `HumanVerdictLabel` records, ids and labels only, to a jsonl that may be tracked; resumes where it stopped; `src/banhammer/annotation/README.md`) | `uv run python -m banhammer.annotation.label_app --items review/messages/pilot/pilot_export.jsonl --output review/messages/<labels>.jsonl --annotator <pseudonym> [--port 7860]` (the pseudonym matches `^[a-z0-9_-]{1,32}$`); it prints a login (user `annotator`, a random password per run) once on the console; open `http://127.0.0.1:7860` and sign in (over an SSH tunnel on the GPU box) |
| Train, calibrate and predict one outer fold (D9, D42), on synthetic data, on the CPU, with a tiny random encoder: no labels, download or GPU needed; writes `checkpoint.safetensors`, `predictions.parquet` (the frame of `evaluation`), `calibration.json`, `fold_report.json` and the DVCLive `metrics.json` to `<output-dir>/fold_<k>/` (default `training.output_dir/synthetic`); `--kind flat` for the flat baseline, `--learning-rate` and `--max-epochs` override `training` for a smoke run; not a DVC stage | `uv run python -m banhammer.models.synthetic_cycle --fold 1 --output-dir <dir>` |
| The training data of the five folds (S5 input, deterministic, no judge, GPU or network): joins `enrichment.output_dir` pairs and `pair_sampling.parquet`, the Step-B labels of `labeling_stepb`, the owner's dev labels (`review/messages/dev_human_labels.jsonl`, which win over the lead model's label) and the owner's dev draw (`dev_draw.jsonl`, whose messages, and the messages that reply to them, have no training row; the test rows stay); pairs the minors guard flags are left out of every fold; the synthetic examples that `labeling_synthetic_check` kept are added as training-only rows (`synthetic_kept.jsonl`, each with the label it was written for and its parent if it has one; the file must exist, and may be empty; the minors guard runs over them again and a flagged one is left out and counted as `synthetic_minor_excluded`); a pair with no lead label is left out and counted, never V0, and the stage stops when more than `training_data.max_unlabelled_fraction` of the pairs have none or when `stepb_labels.parquet` is partial; writes `training_examples.jsonl` and `training_rulesets.jsonl` to `training.data_dir`, which `fold_main` reads, and the DVC metrics file `training_data_report.json` (counts per verdict, fold, role, source and reason left out); waits for `enrichment_invariants_report.json`; `src/banhammer/training_data/README.md` | `uv run dvc repro --single-item training_data_build`, or by hand `uv run python -m banhammer.stages.training_data_build` |
| The same cycle for one fold and one real encoder of `benchmark.encoders` (pinned snapshot, local tokenizer), over the `TrainingData` files of `training.data_dir`; to `<training.output_dir>/<encoder slug>/<kind>/fold_<k>/` (slug: the model id with `/` as `--`, validated); GPU box, and not while the judge is up (D27); not a DVC stage, and no real run yet | `uv run python -m banhammer.models.fold_main <model id> --fold <k> [--kind flat]` |
| Judge and its proxy on the GPU box (start / stop, D27; only one model is served at a time, the 7B with this command, the 9B with the override file of the rows above; a stage whose model is not the served one stops before its first call and prints the command) | `docker compose --profile judge up -d --wait --wait-timeout 1500` / `docker compose --profile judge down` |
| Build the `work` image | `docker compose --profile train build work` |
| Run a command in `work` | `docker compose --profile train run --rm work <cmd>` |

pytest runs with `--strict-markers`, so an unknown marker fails.

## Definition of done

A change is finished only when all of these hold:

1. Lint, format check, type check, import contracts and the unit tests pass.
2. New or changed behaviour has tests.
3. **`CHANGELOG.md` has an entry** under `## [Unreleased]` in one of the Keep a Changelog sections: Added, Changed, Deprecated, Removed, Fixed, Security. Commits typed `refactor:`, `test:`, `style:` or `chore:`, which by definition do not change behaviour, may skip the entry; every other commit needs one.
4. **This file is updated** when the change adds or alters a command, a top-level directory or subpackage, a dependency, a rule here, or an architecture decision.
5. The self-review checklist at the end of this file has been gone through.

`pre-commit` (dev group) is set up with the first code commit. It runs:

- ruff and ruff-format;
- mypy and import-linter as local hooks (`entry: uv run mypy src` and `entry: uv run lint-imports`, `language: system`, `pass_filenames: false`), so they see the project environment. They run in pre-commit rather than in a test because both are whole-project checks that need no fixtures, and a hook fails the commit before the code is shared;
- `detect-secrets` and `nbstripout`;
- a local `notebook-loader-ban` hook: `ruff check --select TID251` on `notebooks/*.ipynb`, so the H16 loader bans apply to notebooks (H15);
- a commit-msg hook that rejects a commit touching `src/` without a `CHANGELOG.md` change, unless its type is one of the exempt types in item 3. It checks the staged files only, so an `--amend` that adds `src/` files must stage the `CHANGELOG.md` entry again. Install it with `pre-commit install --hook-type pre-commit --hook-type commit-msg`.

Every hook repo is pinned to a commit SHA with a `# frozen: <tag>` comment (`pre-commit autoupdate --freeze`). The ruff hook's SHA is that of the tag equal to the ruff version in `uv.lock`. detect-secrets flags the SHAs, so `.secrets.baseline` records them as audited false positives (`is_secret: false`); after an autoupdate, rescan with `detect-secrets scan --baseline .secrets.baseline` and mark the new SHAs the same way.

`git commit --no-verify` is not allowed.

## Code hygiene

### H1. No comments except cited whys and pragmas

The code must explain itself through names, types and small functions. The only comments allowed are:

- **A cited why**: one line in the form `# <source>: <reason>`, where `<source>` is a proposal section (`Proposal 6.1`), a decision id (`D7`), `arXiv:<id>`, or a URL to a library issue. Example: `# D7: V0 admits severity 0 only`. A bare `# D7` is not enough. The hygiene test matches `^# (Proposal \d+(\.\d+)*|D\d+|arXiv:\S+|https?://\S+): \S.*$`.
- **Tool pragmas**: `# noqa: <code>` and `# type: ignore[<code>]`, always with a code and nothing after it (enforced by ruff `PGH003`, `PGH004`; ruff `RUF100` flags unused ones), `# pragma: no cover`, and `# pragma: allowlist secret` for `detect-secrets` false positives.
- A shebang line in an executable script.

When a pragma needs a reason, the cited why goes on the line directly above it, never on the same line:

```python
def build_lora_config(settings: QLoRASettings) -> LoraConfig:
    """Build the LoRA adapter configuration for the Llama Guard baseline."""
    # D3: gpu extra absent on the Pi
    from peft import LoraConfig  # noqa: PLC0415

    return LoraConfig(r=settings.rank, lora_alpha=settings.alpha)
```

Here `LoraConfig` in the signature comes from an `if TYPE_CHECKING:` import at module top.

Formatter pragmas (`# fmt: off`, `# fmt: skip`) are not allowed. Commented-out code is never allowed (ruff `ERA001` catches most of it). A string literal used as a comment is not allowed either. Docstrings and attribute docstrings (a string directly after a class-level assignment) are not comments.

Rationale that has no external source goes into a name (`stable_log_softmax`, `pad_to_multiple_of_eight`) or into the second paragraph of the docstring.

**Enforcement:** `tests/test_hygiene.py`, part of the first code commit, scans every `.py` file in `src/`, `tests/`, `scripts/` and the repository root (`conftest.py`) with `tokenize` and `ast`. It fails on:

- any comment outside the forms above; a cited why must stand alone, so one followed by a further ` # ` comment fails;
- a string or bytes statement that is neither a docstring nor an attribute docstring;
- `while True` (H4);
- in `src/` only, a module that defines public top-level functions and no classes (also counting those under a top-level `if` or `try`) but lacks the `Functional module:` line (H3); `__init__.py` is exempt;
- the `torch.load` rule of H16 (every call passes the literal `weights_only=True`);
- the import rules of H16 that import-linter does not cover. They apply to `src/` and to tests: a test under `tests/<pkg>/` counts as part of subpackage `<pkg>`.

### H2. Single Responsibility Principle

A class or function has one reason to change. Signs of a violation: "and" in the name, a docstring that lists several jobs, or a function that both computes and does I/O. Keep the pure logic in the core and put I/O (files, HTTP, GPU) at the edges, so the core can be tested without them.

### H3. Object-oriented by default

Code is organized into classes with clear responsibilities. Collaborators are passed to the constructor (dependency injection), not created inside, so tests can substitute them. Prefer composition to inheritance. Private helper functions inside a class module are fine.

A module may consist of plain functions only when that is clearly the better form, and its docstring then contains a line `Functional module: <reason>.` Accepted reasons:

- Stateless transformations: metric formulas, text normalization, statistical helpers.
- The library's own idiom is functional: Polars expression builders, DuckDB query modules, HF `datasets.map` callables, collate functions.
- Entry points: DVC stage scripts and CLI `main()`.

These are classes by library contract and need no justification: `nn.Module` (including losses with learned parameters, such as the cumulative-link loss, D18), `Dataset`, `TrainerCallback`, pydantic and pandera models.

A class with a single method and no state is a function in disguise; write the function and give the reason. Do not create an abstract base class or `Protocol` unless there are two implementations, or one implementation plus a test double (example: the judge backend). No speculative abstraction.

When H3 and H6 disagree, H3 wins unless the library's idiom is functional, in which case follow the idiom and add the `Functional module:` line.

### H4. No repetition, no unbounded loops

- Logic that appears a second time is extracted. The only exception is two copies that are expected to diverge; the docstring says so.
- No `while True`. Retries are bounded (`for attempt in range(settings.max_attempts)`), streams are iterators or generators, and polling loops have an explicit stop condition and limit.
- Prefer comprehensions, `itertools` and vectorized NumPy/Polars operations to manual index loops.

### H5. Dependencies

Before adding a dependency, answer:

1. Can the standard library or an existing dependency do it?
2. Is it maintained, and permissively licensed? Note its last release and the state of its issue tracker.
3. Does it ship wheels for both **linux aarch64** (the Pi) and **linux x86_64** (the GPU box)? GPU-only packages go in the `gpu` extra; development tools go in the `dev` dependency group.
4. Is the PyPI name exact, not a look-alike?

Add it with `uv add`, commit `uv.lock`, and record it in `docs/dependencies.md`. This includes packages already chosen by a decision; the D-id goes in the register. Remove the row when the dependency goes. `torch` is changed only by editing `[tool.uv.sources]` (see doc.md 3.1), never with a bare `uv add torch`, which would break the per-platform build. vLLM is never a project dependency; it runs in its own container and is called over HTTP (D3).

Before each milestone, audit the locked dependencies:

```
uv export --locked --all-extras --no-hashes --no-emit-project | uvx --from pip-audit==<pin> pip-audit -r /dev/stdin --no-deps --disable-pip
```

pip-audit evaluates environment markers for the machine it runs on, so run it on both the Pi and in the `work` container. The CUDA torch build is not on PyPI and is checked by hand against PyTorch security advisories. Verify the command on its first run.

Tools that run outside `uv.lock` (the pre-commit hook repos and `uvx` tools) are recorded in the register with group `tool` and a pinned version.

### H6. Challenge the code

Before finishing, ask whether there is a clearer way to write it. "Clearer" means readable on first read. It does not mean clever: nested comprehensions, chained walrus expressions and metaprogramming must earn their place. Prefer the standard idiom of the language and the library.

### H7. Constants and parameters

The test: a value is a **fixed fact** if changing it would change the meaning of the data or the schema. It is a **tunable** if changing it would change a result.

- **Fixed facts** live in a `constants.py` per subpackage: the verdict scale, schema field names, enums for closed sets, regular expressions, file names. Values shared across subpackages live in `banhammer/core/constants.py` (for example `Verdict`) and are never duplicated. `core.constants` is the one constants module every subpackage may import. A subpackage never imports another non-core subpackage's `constants.py`; values it needs move to `core`.
- **Tunables** (thresholds, hyperparameters, sample sizes, seeds, retry counts, timeouts, model ids and their revisions, data directories) live in `params.yaml`. They are loaded into plain pydantic `BaseModel` settings **with no defaults**. Not `BaseSettings`: it also reads environment variables, which would make `params.yaml` no longer the only source. Environment variables carry secrets only (H14).
- **Paths:** directories are tunables in `params.yaml`; file names inside them are fixed facts in `constants.py`. The `outs` in `dvc.yaml` build their directories with `${...}` interpolation from `params.yaml`, so each directory has one source.
- Every DVC stage lists exactly the `params.yaml` keys it reads under `params:` in `dvc.yaml`, one entry per leaf key. A `params:` entry may name a key whose value in `params.yaml` is a mapping only when the stage reads that mapping whole (its field is a mapping, not a settings model, so `read_keys()` yields the mapping's own key); any other section has one entry per leaf, and `tests/stages/test_dvc_pipeline.py` accepts a prefix as covering the leaves under it only for such a key. Otherwise DVC does not rerun the stage when a key changes, or reruns it when a key it never reads changes. A stage module defines `Params(StageParams)`, one field per section, each a settings model with only the keys of that section the stage reads (a view that ignores the rest, joined by the section's full model, which forbids unknown keys); the stage reads `params.yaml` only through `start_stage(Params)` (`core.stage_runtime`: logging, then `Params.load` on the working directory's file; the test rejects a stage module that imports `yaml` or `ParamsFile` or opens a file), and `Params.read_keys()` is what `tests/stages/test_dvc_pipeline.py` compares with `params:`. The same test checks that `cmd` runs an existing stage module, that every `${...}` key in `deps` and `outs` is a declared param, that file names are the constants of the code, and that every dependency exists or is the output of another stage.
- A human-written input of a stage (curated rulesets, review decisions) is a git-tracked file or directory declared in `deps`. A stage declares its outputs file by file when a directory also holds human files, so DVC never deletes them.
- No magic numbers in logic. Ruff `PLR2004` catches them in comparisons; review catches the rest (arithmetic, arguments, tensor shapes).

### H8. Types and data

- Type hints on every function, method and class attribute. mypy runs with `strict = true`, `enable_error_code = ["ignore-without-code"]`, and the pydantic plugin (the pandera plugin too if pandera's own typing needs it). Ruff `ANN401` bans explicit `Any` except where a third-party signature forces it, which needs a `# noqa: ANN401` with a cited reason.
- Third-party libraries without stubs get a per-module `ignore_missing_imports` override in `pyproject.toml`, never a global loosening. The packages in the `gpu` extra (`peft`, `trl`, `bitsandbytes`) are the only ones overridden for being absent on the Pi. A per-module `implicit_reexport = true` override is allowed only where a library exposes a public name through a re-export that mypy strict does not see; today that is `huggingface_hub.utils` (`filter_repo_objects`).
- The authoritative type check runs in the `work` container, which has the full environment. On the Pi it must also pass.
- Records that cross a module boundary or come from outside (files, HTTP, judges) are **pydantic models** with `frozen=True, extra="forbid"`. Internal value objects that never leave a module may be frozen dataclasses. Closed sets are `Enum`s. No loose dicts crossing module boundaries.
- The five D28 boundary artifacts (rules, canonical clusters, messages, pairs with folds, labels) are Parquet files with a pandera schema in the subpackage that owns them. Other stage outputs (embeddings, call cache, predictions, metrics, checkpoints) use the format that fits them. If they are records, they are typed with pydantic.
- No mutable default arguments and no module-level mutable state. The module-level `logger` (H12) is the one exception.

### H9. Docstrings

Every module, package `__init__.py`, public class, public method and public function has a docstring: one line by default, a short paragraph at most, Google style. It says what the object is for.

- The `Args:` section is optional and lists only the parameters that are not obvious from name and type. Ruff `D417` is ignored for this reason.
- `__init__` is documented in the class docstring (`D107` ignored).
- Magic methods need no docstring (`D105` ignored).
- Tests need no docstrings.

Ruff `D` enforces the rest.

### H10. Size limits

Cyclomatic complexity at most 10 (`max-complexity = 10`) and at most 5 parameters per function (`max-args = 5`; group the rest into a settings object). Both are set explicitly in `pyproject.toml`. Functions should be short enough to read without scrolling. A long function means a missing abstraction.

### H11. Errors

Raise specific exceptions. Each subpackage defines its own in `errors.py`, deriving from `banhammer.core.errors.BanhammerError`. No bare `except`, no `except Exception: pass`, no swallowed errors. Validate at the boundaries and fail fast (D28).

### H12. Logging, paths and randomness

- Use `logging` through one module-level `logger = logging.getLogger(__name__)`, never `print` (ruff `T20`).
- Logs and notebooks never contain raw message text or user data; log ids and counts. pandera's own errors quote the failing rows, so a boundary frame is validated through a wrapper that reports the check, the column and a count only (`banhammer.messages.validate_frame`), never with `Schema.validate` directly where the error can reach a log.
- Use `pathlib` for paths (ruff `PTH`). Never hard-code absolute paths; paths are built as described in H7.
- Randomness is explicit. Seeds come from `params.yaml`, and one seeding helper in `core` seeds Python, NumPy, torch, CUDA and `DataLoader` workers at the start of each stage. Code that draws random numbers receives a `numpy.random.Generator` or `torch.Generator`. Results on the Pi and the GPU box are not expected to match bit for bit.

### H13. Tests

- `tests/` mirrors `src/banhammer/`. Every public class has unit tests. Markers `gpu` and `integration` are registered in one root `conftest.py`.
- **Hypothesis property tests** cover policy engine monotonicity (D8) and the verdict–severity grid (D7).
- **The split invariant suite** (D28) is a set of pytest tests on the real artifacts, run as a DVC stage that blocks the pipeline. It is mandatory in `dvc.yaml`. It is `tests/stages/test_split_invariants.py`, run in-process by the `split_invariants` stage (`InvariantStage`), which fails on a skipped test too; the checks themselves are `banhammer.pairing.SplitInvariantChecker`, unit-tested on synthetic artifacts in `tests/pairing/`; since D42 it checks each outer fold (no test message and no held-out ruleset in the training set of its fold). The test file skips when the artifacts do not exist, so the default unit run passes on a machine without data.
- Unit tests make no network calls and need no GPU. `gpu` tests need CUDA; `integration` tests call real backends and run only on request.

### H14. Security and data

- Secrets (API keys, `VLLM_API_KEY`, `OPENROUTER_API_KEY`) come from environment variables or an untracked `.env`. They are never committed or logged. A `detect-secrets` pre-commit hook checks commits. The owner's acceptance of sending Step-B pairs, with their message text, to a pinned zero-data-retention provider that does not collect data is recorded in the D43 amendment of 2026-12-04 (`docs/reviews/architecture/doc.md`).
- Datasets, model weights and caches are never committed to git; DVC tracks them.
- On each machine DVC's own cache is a private 0700 directory outside the repository (`dvc cache dir --local`, `docs/docker.md` "Private DVC cache"), because it holds the same private data as the workspace; for the same reason every checkout's root is 0700.
- Services bind to `127.0.0.1` and are reached through SSH tunnels (D3).
- Respect the terms and anonymization conditions of every dataset (proposal 4.6), and record provenance in the manifests. The Discord pool (`fvdfs41/Discord-Unveiled`) is research use only: its raw and processed messages are never redistributed, the DVC remote stays private, the adapter keeps only the fields the project needs and replaces the raw channel and server ids with hashes (deviation in `docs/reviews/architecture/doc.md`).

### H15. Notebooks

Notebooks live in `notebooks/` and are for exploration only. They are excluded from ruff and never imported. Their outputs are stripped before commit (`nbstripout`), so no raw message text reaches git. Logic the pipeline needs moves into `src/` with tests. The H16 loader bans and the `weights_only=True` rule bind notebooks too, even though ruff excludes them: the `notebook-loader-ban` pre-commit hook runs `ruff check --select TID251` on the notebooks (explicit paths bypass the exclusion), and the `weights_only` rule is left to review there.

### H16. Pipeline and ML

- **DVC.** A stage is a pure function of its declared `deps`, `params` and `outs`; it reads no path it has not declared. `dvc.lock` is committed from the first real run; until then no stage has had a real run (the first rulesets are in `rulesets/`, but no stage has been run under `dvc repro` yet), so there is none. Each stage's `cmd` is `python -m banhammer.stages.<stage>`, run from the repository root with the project environment on the `PATH` (`uv run dvc repro` provides it; the `work` image has `/opt/venv/bin` on it). Metrics go through DVCLive (D5): `dvclive` is a runtime dependency, so `dvc` is part of the runtime closure too, and `PowerStage` (`power_simulation`) is its first user.
- **Models and downloads.** Every Hugging Face model and dataset id in `params.yaml` has a pinned `revision`. `trust_remote_code=True` is not allowed. Weights load from safetensors, or with `torch.load(..., weights_only=True)`. The `weights_only` rule needs `torch>=2.15.0`: GHSA-v32g-mr63-3j83 (a file read through `weights_only` loading) affected 2.14.x and is fixed in 2.15.0, so the torch range in `pyproject.toml` never goes below it. The loaders behind CVE-2026-136426..136433 (ZDI-26-1052..1059, rejected upstream as expected behaviour, so no fix will come) are banned and the risk is accepted permanently: `torch.export.load` and `torch.export.pt2_archive`, `torch._inductor.aoti_load_package` and `torch._inductor.package`, `torch._export.aot_load`, `torch._C._aoti.AOTIModelPackageLoader`, `torch.hub.load` and `torch.hub.load_state_dict_from_url`, the `torch.utils.model_zoo` module (it re-exports the hub loader as `load_url`, CVE-2026-136431) and the `torch.distributed.checkpoint` module and `torch.compiler.load_compiled_function`. Two loaders outside the CVE set are banned for the same reason: `torch.compiler.load_cache_artifacts` (unpickles cache artifacts) and the `torch.package` module (`PackageImporter` runs shipped code). `torch.jit.load` is not banned. Ruff `TID251` enforces the list through `[tool.ruff.lint.flake8-tidy-imports.banned-api]`, and `tests/test_banned_torch_loaders.py` checks that each name is flagged and still exists in the installed torch. `banned-api` cannot see keyword arguments, so the hygiene test (`tests/hygiene_checker.py`) separately requires every call that resolves to `torch.load` or `torch.serialization.load` (through `import torch`, `from torch import load`, aliases) to pass the literal `weights_only=True`: a bare call, `weights_only=False` or a non-literal value fails, because `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` can turn a bare call into a full unpickle. The one pickle read is `core.pickle_weights.PickleWeightsConverter`, for the encoders that publish no safetensors (`PICKLE_ONLY_WEIGHTS`): the file is hash-checked before it is opened, and `verify_snapshot` still refuses a pickle everywhere else. These bans are a lint guard for honest code: dynamic access through `getattr` or `importlib` is not detected, and review catches it.
- **PyTorch.** Device and dtype are passed in, never hard-coded (`.cuda()` is not allowed), so code runs on the Pi too. Inference and metric computation run under `torch.inference_mode()`. Steps that fit parameters on predictions, such as temperature scaling (D9), do not. `forward` has no side effects.
- **Polars and DuckDB.** Prefer lazy frames and expressions. SQL is parameterized; never build it with f-strings from data. No `.to_pandas()` on the full message pool.
- **Language model calls.** Every judge call goes through the call cache (D24), with a timeout, bounded retries and the budget stop. Every HTTP client sets an explicit timeout.
- **Imports.**
  - `core` imports from no other subpackage, and `embeddings` imports only `core`; `annotation` is a layer of its own above the pipeline subpackages and below `stages`, so no pipeline subpackage imports it; `training_data`, which reads the outputs of several pipeline subpackages, sits between them and `annotation`, so only `stages` imports it. This is enforced by an import-linter `layers` contract (dev group): `core` is the bottom layer, `embeddings` sits above it, the pipeline subpackages above that, and `stages` (the DVC entry points) on top, imported by no one.
  - Subpackages import each other only through their public `__init__` exports, never another non-core subpackage's `constants.py` or private modules. `core` modules, `core.constants` included, are importable everywhere. This is enforced by the hygiene test.
  - No relative imports beyond the current package (ruff `TID252`).
  - Imports of `gpu`-extra packages may sit inside functions with `# noqa: PLC0415` and the cited why on the line above (H1).
- **Library hooks.** Code whose signature a library forces, with unused arguments, uses the matching noqa with the cited why on the line above, naming the library:
  - `ARG002` for methods such as `TrainerCallback` hooks;
  - `ARG001` for free-function callbacks;
  - `ANN401` for a forced `**kwargs: Any`.

  Lambdas with unused arguments are replaced by named functions.

## Layout

```
src/banhammer/
  core/          constants, errors, settings (including `StageParams`), the sanction and sanction-ladder schema (D41), error-message clipping of untrusted values, records, seeding, device choice and stage start-up (`start_stage`), union-find, atomic file writes, model snapshot (the one safe path for Hugging Face downloads, and the allow-list check every model load runs) and the pickle converter (`pickle_weights`, the one place a `pytorch_model.bin` is read: a sha256 recorded per model and commit, `weights_only` loading, flat dict of tensors, written back as safetensors; D26)
  embeddings/    shared LaBSE embedder and exact neighbour search (D13-D15)
  rules/         S1 rule corpus: curated YAML rulesets, atomize, candidates, canonicalize (stage classes), review files
  messages/      S2 message pool: ingest (source adapters), language ID, dedup, sampling (stage classes `IngestStage`, `BuildStage`), and the D44 enrichment: mining signals and design (`MiningStage`), external-set adapters (`ExternalStage`) and the new pool rows (`EnrichedPoolBuilder`)
  pairing/       S3 pairs, the 5 outer folds of ruleset cross-validation (D42: every ruleset held out in one fold, channels dealt into the same folds, pair rows with `fold`, `role` and `ruleset_heldout`), per-fold split invariants (stage classes `PairBuildStage`, `InvariantStage`), and the D44 enrichment of the frozen pairs with mined and external ones (`EnrichmentBuildStage`, `pair_sampling.parquet`); imports `core`, `rules` and `messages` through their public exports
  labeling/      S4 judge cascade, call cache, calibration gate: so far the judge client (the HTTP backends over one chat exchange, `ChatExchange`: the local vLLM and OpenRouter for one pinned provider with zero data retention, `OpenRouterJudgeBackend`; cache, budget stop in calls or dollars, retries, D24), the bot-command filter of the message pool, which also cuts the bot invocation off the commands it keeps (D39, `InvocationStripper`; stage class `CommandStage`), the presort of the entailment review queue by the judge's P(same), read from token logprobs, both orders (D34, stage class `PresortStage`), and the Stage-1 verdict of every pair under the two-step prompt `verdict-v3` with its Stage-2 trigger, the owner's dev draw and the export of the pilot items, and the Step-A bake-off of `hit_bakeoff.hit_variant` and the judge model on the owner's dev labels (`HitBakeoffStage`, `HitDetector`; the prompt is `verdict-v3`, with the optional `single_subject` of a ruleset), and the by-hand Step-B comparison of hosted candidates on the same labels (`StepBStage`, `StepBJudge`, `VerdictStep`, `CacheOnlyBackend`; `openrouter` and `stepb_bakeoff` sections), and the hosted Step-B labelling of every pair with a hit by a lead model and a second opinion, with its spot-check queue (`StepBLabellingStage`, `StepBPanel`, `OrderedWorkers`, `RetryPacer`, `PairScope`, `Stage1Hits`, `SpotCheckQueue`, `StepBLabellingStore`; `stepb_labelling` section; DVC stage `labeling_stepb`), and the panel check of the owner's synthetic V2 and V3 examples by the same two models with every rule a hit (`SyntheticCheckStage`, `SyntheticScope`, `SyntheticStore`, `SyntheticExample`; `synthetic_check` section; DVC stage `labeling_synthetic_check`) (D43, stage classes `Stage1Stage`, `DevExportStage`, `PilotExportStage`, with `MinorPairScreen` leaving the pairs the minors guard flags out of both exports, D44; since D44 the four stages read the enriched pool, whose texts `PoolMessages` reads with the stripped commands of the frozen and the mined files, and the exports leave out the pairs of training-only messages; the Stage-2 clients and the cascade resolution are not built); imports `core`, and `rules` and `messages` through their public exports (`validate_frame`, and the id-format constants behind `PAIR_ID_PATTERN`)
  annotation/    Label Studio export/import, Gradio review apps (D23)
  models/        S5 models: the cumulative-link ordinal loss (D18) and the joint decode on the valid grid (D7), the rule-conditioned cross-encoder and the flat baseline over an injected encoder, the input builder and length-grouped batching (D16, D25), the keyword matcher (D10), the throughput benchmark of the D26 encoders, and the training of one outer fold (D42): the training input contract (`TrainingData`, long-format rows with fold, role and inclusion probability, owned here because `models` imports only `core`), the inner split by ruleset and channel (the rows of the channel `SYNTHETIC_CHANNEL_ID` of `core` are never validation: they train unless their ruleset is set aside for validation, and are then dropped and counted apart), `FoldTrainer` (fp32 weights with bf16 autocast, early stopping on the verdict QWK, safetensors checkpoints, DVCLive), temperature scaling (D9) and the predictions frame the `evaluation` reads (`FoldRunner`, entry points `fold_main` and `synthetic_cycle`, no DVC stage yet; `src/banhammer/models/README.md` describes the `foreach` stage to add); imports `core`. Still to come: training over real labels, the Llama Guard QLoRA
  training_data/ S5 input: the `TrainingData` files of `training.data_dir` built from the enriched pairs with their folds, the sampling design (D44), the Step-B labels (the lead model's verdict, severity and cited rule) and the owner's labels, which win over the lead's: `PairLabelResolver`, `DevHoldOut` (the training rows of the messages of the owner's dev draw, and of those that reply to one, are left out, the test rows stay), `MinorExclusion` (the pairs the minors guard flags are left out of every fold), `TrainingDataSettings` (`training_data.max_unlabelled_fraction`), `ExampleFactory`, `PoolRows`, `ExtraExpander` and `extras_of` (the synthetic training-only examples the panel check kept become `ExtraExample`s, with their parent), `TrainingDataBuilder`, `TrainingDataSources`, `TrainingDataStage`, and the report of the counts per verdict, fold, role, source and reason left out; imports `core`, `models` and `rules`, and `pairing`, `labeling` and `messages` through their public exports; above the pipeline subpackages in the import-linter layers, so only `stages` imports it
  policy/        S6 policy engine: verdict, severity, cited rule and history to an action; the ladder of the cited rule's ruleset or the standard one (D41)
  evaluation/    S7 metrics, cluster bootstrap, slices (the `cluster_novelty` slice per outer fold, `NoveltyLabeller`, D42), the pooling of the folds' test predictions (`pool_folds`), fairness, importance weights per pair (D44: `attach_sampling`, the `source` and `heldout_ruleset` slices, the V0, V1, V2-or-higher and V3-alone headline), the report (`EvaluationRunner`, `ReportStage`, `PredictionStore`, the `evaluation_report` section) and the synthetic study it can run on (`SyntheticPredictions`, `evaluation_synthetic` section), and the power simulation of doc 4.4 (synthetic hierarchical pairs, hold-out or cross-validation design, decided by the same bootstrap; stage class `PowerStage`): code over NumPy arrays, with I/O only in `PowerStage`; imports `core`
  stages/        DVC entry points, one module per stage of `dvc.yaml` (`python -m banhammer.stages.<stage>`): `Params`, wiring and `main()` only; top layer, imports the subpackages through their public exports; `evaluation_report`, `evaluation_synthetic` and `labeling_stepb_bakeoff` are not in `dvc.yaml` (the first waits for the predictions of S5, the second is a by-hand tool, the third spends money on hosted calls), and `tests/stages/test_dvc_pipeline.py` lists them in `NOT_IN_THE_PIPELINE`
scripts/         pre-commit helper scripts (commit-msg changelog gate); tests/scripts/ covers them
tests/           mirrors src/banhammer/
notebooks/       exploration only
rulesets/        curated ruleset YAML files (`rules.rulesets_dir`), tracked by git, input of `rules_atomize`
prompts/         the few-shot examples of the judge prompt (`stage1.prompts_dir`: `verdict_examples.json`, 12 synthetic examples approved by the owner, no pool message), tracked by git, input of `labeling_stage1`
review/          human review decisions (`rules.review_dir`: `review/rules/`), tracked by git; the review queues DVC writes beside them are ignored by git; `review/messages/` holds calibration labels (message ids and labels only, never message text) and, the git-ignored directory `review/messages/pilot/`, the pilot export of `labeling_pilot_export` (the items with message text, their hidden stratum key and the dev ids; a human label file beside it, in `review/messages/`, stays tracked)
docs/            proposal, reviews, dependencies.md, docker.md, rules.md, workstreams.md
docker/          judge reverse-proxy configuration (nginx)
Dockerfile       project image for the GPU box (D3; installs with uv sync --locked)
compose.yaml     judge and work services, build context is the repository root
params.yaml      tunable values (DVC)
dvc.yaml         pipeline stages
```

Each subpackage has `constants.py` and `errors.py` as needed. Data lives in DVC-tracked directories, never in git.

## Tooling configuration

Ruff, in `pyproject.toml`:

- **Selected rule sets:** `E`, `W`, `F`, `I`, `N`, `UP`, `B`, `A`, `C4`, `C90`, `SIM`, `RET`, `PTH`, `PL`, `ERA`, `T20`, `BLE`, `S`, `TRY`, `PERF`, `ARG`, `ANN`, `TID`, `PGH`, `D` (Google convention), `RUF`. Line length 100.
- **Ignored globally:**
  - `TRY003`: conflicts with the exception messages H11 asks for.
  - `D206`, `D300`: conflict with the ruff formatter. Any other formatter-conflict warning ruff prints on its first run is added here.
  - `D105`, `D107`, `D417`: see H9.
- **`tests/**`:** also ignore `S101`, `PLR2004`, `D`, `ARG`, `ANN`, and `RUF001`–`RUF003`, because moderation fixtures contain homoglyphs and typographic quotes on purpose.
- `S311` stays on: stdlib `random` is not used (H12).
- **`flake8-tidy-imports`:** `banned-api` lists the torch loaders banned by H16 (`TID251`).
- **`pep8-naming`:** `ignore-names` covers ML idiom: `X`, `X_*`, `F` (as in `import torch.nn.functional as F`).
- **`notebooks/`:** excluded.

mypy: `strict = true`, `enable_error_code = ["ignore-without-code"]`, the pydantic plugin, and the per-module overrides described in H8.

## Git

Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `style:`, `chore:`, `build:`). Dependency changes use `build(deps):`, which needs a CHANGELOG entry; `chore:` is for housekeeping that changes nothing users or the pipeline see. One concern per commit. Never commit to `main` directly once code exists; use a branch.

## Self-review checklist

Before declaring a change done:

- [ ] Each new class or function has one responsibility (H2), and any plain-function module states why (H3).
- [ ] Every comment is a cited why or a pragma with a code (H1).
- [ ] No duplicated logic, no `while True` (H4).
- [ ] Fixed facts are in `constants.py`, tunables in `params.yaml` and declared in `dvc.yaml` (H7).
- [ ] Any new dependency passed H5 and is in `docs/dependencies.md`.
- [ ] Types are complete; mypy strict passes (H8).
- [ ] I looked for a clearer way to write it (H6).
- [ ] Tests cover the change (H13); no raw message text in logs (H12).
- [ ] `CHANGELOG.md` has an entry; this file is updated if affected.
