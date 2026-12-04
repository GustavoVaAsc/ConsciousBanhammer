# Banhammer

Banhammer is a research project on rule-conditioned, graduated content moderation in Spanish and
English. Given a community's ruleset and a message (with its parent message), a classifier returns
a verdict from V0 (no violation) to V3, an ordinal severity from 0 to 3, and the rule it cites. A
deterministic policy engine then turns the verdict, severity and rule into a sanction. The
project takes as given that a model that reads and understands a community's own rules performs
better than one that does not: that comparison is out of scope, because it should hold. The
problem to solve is the adaptation, how to make a model use the rules it is given, in Spanish and
in English (proposal, sections 1 to 3).

On the science side the proposal is a dataset modification: the rules and the messages are paired
into a modified dataset that serves both the system and its evaluation. The evaluation proposal
may need more metrics than the ones known today, to show that the model is reliable and that the
system does not overfit.

The project is in the data-preparation phase. The rule corpus and the message pool have code and
a pipeline. The evaluation library (metrics, cluster bootstrap, slices) exists, with a power
simulation stage; nothing evaluates predictions yet. The classifier and the policy engine are not built yet.

## Contents

- [Status](#status)
- [Repository map](#repository-map)
- [Getting started](#getting-started)
- [Getting the data](#getting-the-data)
- [DVC remote](#dvc-remote)
- [Running the pipeline](#running-the-pipeline)
- [The judge service](#the-judge-service)
- [Inference](#inference)
- [Contributing](#contributing)

## Status

Taken from [docs/workstreams.md](docs/workstreams.md). Steps 2, 3 and 6 are human work. The
workstreams file records no status for steps 7 to 13, so "Not in the tree" means no code for the
step exists in the repository yet.

| # | Step | Status |
|---|---|---|
| 0 | Bootstrap: packaging, hygiene tests, import contracts, `core`, `params.yaml`, `dvc.yaml`, DVC | Done (PR #2) |
| 1 | Docker on the GPU box: pinned CUDA and vLLM images, `compose.yaml`, smoke tests | Done (PR #3) |
| 2 | Ethics and terms check for every external corpus (proposal 4.6) | Human, open |
| 3 | Harvest the first 15 English rulesets, 3 held out | Human, open |
| 4 | S1 rules: atomize, LaBSE candidates, NLI entailment, union-find, review queues | Code in `src/banhammer/rules/` and `src/banhammer/stages/` |
| 5 | S2 messages: ingest, language ID, deduplication, sampling | Code in `src/banhammer/messages/` and `src/banhammer/stages/` |
| 6 | Verdict Standard v0.2 and the 200-item gate pilot in Label Studio | Human, open |
| 7 | S3 pairing: pairs, grouped folds, split invariant suite | Code in `src/banhammer/pairing/` and `src/banhammer/stages/` |
| 8 | S4 labeling: call cache, judge client, Stage-2 clients, calibration gate | Not in the tree |
| 9 | S5 models: cross-encoder, ordinal loss, joint decoding, baselines | Not in the tree |
| 10 | S6 policy engine with property tests | Code in `src/banhammer/policy/` (library, no stage yet) |
| 11 | S7 evaluation: metrics, bootstrap, slices | Library in `src/banhammer/evaluation/`, no stage that evaluates predictions yet |
| 12 | Judge run over the minimal-pipeline pairs | Not in the tree |
| 13 | Train and evaluate the baselines and the classifier; power simulation | Only the power simulation (`power_simulation` stage, synthetic data) is in the tree |

## Repository map

| Path | What it holds | Read first |
|---|---|---|
| `src/banhammer/core/` | Shared constants, errors, the `params.yaml` reader, seeding, union-find, atomic writes, the one safe model download | [core README](src/banhammer/core/README.md) |
| `src/banhammer/embeddings/` | The LaBSE embedder and the exact neighbour search | [embeddings README](src/banhammer/embeddings/README.md) |
| `src/banhammer/rules/` | S1: the rule corpus, candidate pairs, canonical clusters, review loop | [rules README](src/banhammer/rules/README.md) |
| `src/banhammer/messages/` | S2: the message pool, pseudonymization, language ID, duplicates, sampling | [messages README](src/banhammer/messages/README.md) |
| `src/banhammer/pairing/` | S3: the pairs of messages and rulesets, the 5 outer folds of ruleset cross-validation (D42), the split invariants | [pairing README](src/banhammer/pairing/README.md) |
| `src/banhammer/policy/` | S6: the deterministic policy engine, its ladder and crisis rules (library, no stage yet) | [policy README](src/banhammer/policy/README.md) |
| `src/banhammer/evaluation/` | S7: metrics, the cluster bootstrap and the slices, as a library, and the power simulation stage | [evaluation README](src/banhammer/evaluation/README.md) |
| `src/banhammer/stages/` | The DVC entry points, one module per stage of `dvc.yaml` | [stages README](src/banhammer/stages/README.md) |
| `rulesets/` | Curated ruleset YAML files, written by hand and tracked by git | [docs/rules.md](docs/rules.md) |
| `review/rules/` | Human decisions on the rule review queues | [docs/rules.md](docs/rules.md#review-files) |
| `docs/` | Proposal, architecture review, rule format, Docker, dependency register, workstreams | [Architecture decisions](docs/reviews/architecture/doc.md) |
| `docs/docker.md` | The `judge` and `work` Docker profiles on the GPU box | [docs/docker.md](docs/docker.md) |
| `docs/dependencies.md` | Every dependency, with the reason it is here | [docs/dependencies.md](docs/dependencies.md) |
| `tests/` | Tests, mirroring `src/banhammer/` | [Running the checks](#running-the-checks-and-tests) |
| `AGENTS.md` | The code rules and the commands table | [AGENTS.md](AGENTS.md) |

Not yet in the tree: `labeling/`, `annotation/` and `models/`.

## Getting started

### Prerequisites

| For | Needs |
|---|---|
| Any machine | Python 3.12 (`requires-python` in `pyproject.toml` is `>=3.12,<3.13`), [uv](https://docs.astral.sh/uv/), git |
| The GPU box | Docker, an NVIDIA GPU with about 16 GB of memory, an NVIDIA driver from a fixed release listed in [docs/docker.md](docs/docker.md#host-driver), and the NVIDIA container toolkit (not documented in this repository yet) |

Know what your machine can do before you plan the work: the unit tests and the pipeline stages run
on a CPU, but the judge and the models need an NVIDIA GPU with about 16 GB of memory, and the
judge and the training runs share that card, so they take turns (D27). A machine without that
card can still carry the work through the data stages.

Do not run the GPU containers on an affected driver. The "Host driver" section of
[docs/docker.md](docs/docker.md#host-driver) lists the versions and the advisory behind them.

### Install

On any machine:

```
uv sync --locked
```

On the GPU box, build the `work` image. The `Dockerfile` installs the locked environment with the
`gpu` extra (`uv sync --locked --no-install-project --extra gpu`):

```
docker compose --profile train build work
```

The [work section of docs/docker.md](docs/docker.md#work-training-dvc-tests) describes how to run
commands in the image. The image is rebuilt after a change to `pyproject.toml` or `uv.lock`.

### Running the checks and tests

These are the commands of the Commands table in [AGENTS.md](AGENTS.md#commands):

| Purpose | Command |
|---|---|
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Type check | `uv run mypy src` (the authoritative run is in the `work` container) |
| Import contracts | `uv run lint-imports` |
| Unit tests, any machine (parallel; `-n 0` for a serial run) | `uv run pytest -m "not gpu and not integration"` |
| Unit and GPU tests, GPU box | `uv run pytest -m "not integration"` |
| Integration tests (real backends, may spend API budget) | `uv run pytest -m integration`, only when asked |

### Pre-commit

Install the hooks once per clone:

```
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

The hooks run ruff, mypy, import-linter, detect-secrets and nbstripout, and a commit-msg check
that rejects a change to `src/` without a `CHANGELOG.md` entry (AGENTS.md, Definition of done).
`git commit --no-verify` is not allowed.

## Getting the data

No dataset is committed to git. DVC tracks the data (AGENTS.md H14). Work through these steps
before you run the message stages. The list of sources is Appendix A of the proposal
([docs/117002029_NLP_PropuestaProyecto.pdf](docs/117002029_NLP_PropuestaProyecto.pdf)); `pdftotext
-layout` prints it.

1. **Hugging Face token.** Create a read token and run `hf auth login` on the host. The `work`
   container mounts `~/.cache/huggingface`, so the login reaches it too.
2. **Discord Unveiled.** `fvdfs41/Discord-Unveiled` is ungated, so no terms acceptance or token
   is needed for it, and its commit is already pinned in `messages.source.revision`.
   `messages_ingest` downloads a seeded selection of its server files (about 16 GB with the
   default `messages.source.selection`), so check the free space in `messages.raw_dir` first.
   Use it for research only and never share the raw or the processed messages: Discord says
   collecting this data without its written consent breaks its terms of service
   ([deviation](docs/reviews/architecture/doc.md), [terms research](docs/research/discord-corpora-and-terms.md),
   [replacement research](docs/research/hf-discord-replacement.md)).
3. **Kaggle.** Create an API token and save it as `~/.kaggle/kaggle.json`, then run
   `chmod 600 ~/.kaggle/kaggle.json`. Accept the rules of the two Jigsaw competitions on Kaggle
   before you download them (the Jigsaw Toxic Comment Classification Challenge and the Jigsaw
   Multilingual Toxic Comment Classification competition).
4. **Registration-based shared tasks.** EXIST, DETOXIS and DETESTS-Dis require a registration on
   their sites. HatEval's link is not recorded in the proposal yet.
5. **Public GitHub sources.** The VTuber live-chat dataset, the spanish-reddit-dialogues-corpus,
   the moderator-perceptions dataset and the Stack Overflow question-quality dataset are public.
   Read each source's terms before use.
6. **Rulesets.** Curators write them by hand into `rulesets/`, one YAML file per community, in
   the format of [docs/rules.md](docs/rules.md).

Only `fvdfs41/Discord-Unveiled` is wired into code today (`messages_ingest`). The other sources
belong to later workstreams and have no loader in the tree.

## DVC remote

The architecture calls for two remotes: an SSH remote, and a copy on local disk (the data remote
row of section 3 of [the architecture review](docs/reviews/architecture/doc.md)). The `dvc-ssh`
plugin is not installed, so an SSH remote needs it first. Adding it is a dependency change, which
goes through the checks of AGENTS.md H5 and a row in [docs/dependencies.md](docs/dependencies.md).

Add the remotes once per clone. The credentials go to `.dvc/config.local`, which Git ignores
(`.dvc/.gitignore`):

```
uv run dvc remote add -d local-disk /path/to/dvc-storage
uv run dvc remote add gpu-box ssh://<host>/<path>/dvc-storage
uv run dvc remote modify --local gpu-box user <user>
```

Then move the data:

```
uv run dvc push
uv run dvc pull
```

## Running the pipeline

The pipeline is defined in `dvc.yaml`, and each stage is a module of
`src/banhammer/stages/`. The [stages README](src/banhammer/stages/README.md) shows the graph,
each stage's inputs and outputs, the review steps, and what blocks a run today.

```
uv run dvc repro
```

## The judge service

The judge is a local vLLM server with a reverse proxy in front of it. It runs on the GPU box and
shares the card with training, so the two profiles take turns (D27). The
[docker page](docs/docker.md) explains the services, the pins and the smoke tests.

```
docker compose --profile judge up -d --wait --wait-timeout 1500
docker compose --profile judge down
```

The first command starts the judge and waits until it is healthy. The second stops it and frees
the GPU. The judge listens on `127.0.0.1:8000` only.

## Inference

Inference is not available yet. The classifier (S5) and the policy engine (S6) are not built.

The planned flow, from the architecture review and the proposal, is this. The classifier takes a
ruleset, a message and its parent message as input. It returns a verdict (V0 to V3), a severity
(0 to 3, valid for the verdict) and the cited rule. The policy engine takes that output and returns
a sanction. The policy engine acts only on V2 and V3 (D31), a rule's sanction hint overrides the
default sanction (proposal, section 4.1), and a discretion flag routes the case to human review
(D32).
No command or API exists for this yet.

## Contributing

- Read [AGENTS.md](AGENTS.md) before you write code. It holds the code rules (H1 to H16), the
  Definition of done and the self-review checklist.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/): `feat:`,
  `fix:`, `refactor:`, `test:`, `docs:`, `style:`, `chore:` and `build:`.
- A change that touches `src/` needs an entry under `## [Unreleased]` in
  [CHANGELOG.md](CHANGELOG.md), in a Keep a Changelog section (Added, Changed, Deprecated,
  Removed, Fixed, Security). Commits typed `refactor:`, `test:`, `style:` or `chore:` may skip it.
- Work on a branch. Do not commit to `main` directly.

## See also

- [Architecture decisions](docs/reviews/architecture/doc.md): D1 to D32, and the deviations from the proposal.
- [Proposal](docs/117002029_NLP_PropuestaProyecto.pdf): the research design and the datasets.
- [Workstreams](docs/workstreams.md): the steps and their dependencies.
