# core

`core` holds the shared foundations that every other subpackage of `banhammer` uses: fixed
facts such as the verdict scale, the error base class, the reader for `params.yaml`, seeding,
a union-find for grouping, atomic file writes, and the one safe path for Hugging Face downloads.

It is the bottom layer of the project. `core` imports no other `banhammer` subpackage, and every
other subpackage may import it. The import-linter contract in `pyproject.toml` enforces the
layering (`core`, then `embeddings`, then the pipeline subpackages, then `stages` on top), and
AGENTS.md H16 states the rule.

## Contents

- [Modules](#modules)
- [Diagram](#diagram)
- [Configuration](#configuration)
- [Design notes](#design-notes)
- [Running the tests](#running-the-tests)
- [Safety notes](#safety-notes)
- [See also](#see-also)

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `constants.py` | `Verdict`, `VERDICT_ORDINALS`, `VALID_SEVERITIES`, `SEVERITIES`, `SanctionKind`, `Language`, `SEED_LIMIT`, `COMMIT_HASH_PATTERN`, `MODEL_SNAPSHOT_PATTERNS`, `PARAMS_FILE_NAME`, `CORE_SECTION`, among others | Fixed facts shared across subpackages. `Verdict.admits` checks a verdict and severity pair against the valid grid (D7). |
| `records.py` | `HumanVerdictLabel`, `HumanLabelReader` | The human verdict label written by `annotation` and read by `labeling`: ids and the label only, never message text; `annotator` is a pseudonym (`ANNOTATOR_PATTERN`); a skipped record ("can't judge") has no label. `HumanLabelReader` reads the jsonl and resolves superseded records (the last record of a pair is in force). |
| `text.py` | `clip`, `clip_all` | Short descriptions of untrusted values for error messages: a string cut at 40 characters, the type name of anything else (H12). |
| `sanctions.py` | `Sanction`, `SanctionLadderSpec` | The schema of a sanction (content action, ban, or a timeout with an ISO-8601 duration) and of a sanction ladder (prior-violation bands and a table by severity and band, refused unless monotone, D8). Shared by `params.yaml` (`policy.ladder`) and the `sanctions` block of a ruleset file (D41). `Sanction.order_key` orders a content action, timeouts by length, then a ban. A timeout is at most `MAX_TIMEOUT` (28 days), a ladder has at most `MAX_PRIOR_BANDS` (10) bands, and a duration is ASCII digits only. |
| `errors.py` | `BanhammerError` and its subclasses `SettingsError`, `SettingsDefinitionError`, `UnknownKeyError`, `InvalidKeyError`, `ModelSnapshotError` | Exception base and the errors raised by `core`. Each subpackage adds its own subclasses in its `errors.py`. |
| `settings.py` | `SettingsModel`, `SeedSettings`, `CoreSettings`, `ParamsFile`, `StageParams` | Reads sections of `params.yaml` into frozen pydantic models. Models have no defaults, and no environment variables are read (D4). `SeedSettings` reads only `core.seed`; `StageParams` is the base of each stage's `Params` class, and its `load` and `read_keys` methods give the keys the stage reads. |
| `stage_runtime.py` | `start_stage`, `seed_and_select_device` | What every DVC stage entry point does first: `start_stage` configures logging and loads the `StageParams` of the stage; `seed_and_select_device` seeds the generators from `core.seed` and returns the device. |
| `device.py` | `select_device` | Returns the CUDA device when one is available, else the CPU. Stages pass the result on, so no code hard-codes a device (H16). |
| `seeding.py` | `Seeder` | Seeds Python, NumPy, torch and CUDA from the `core.seed` value, and hands out named, independent random streams. |
| `union_find.py` | `UnionFind` | Disjoint-set forest over `str` or `int` keys. A group's id is its smallest key, so the ids do not depend on the order of the unions. |
| `atomic_write.py` | `atomic_destination` | Context manager that writes to a temporary file beside the target, fsyncs it, and renames it over the target only if the block succeeds. |
| `model_snapshot.py` | `download_snapshot`, `verify_snapshot` | Downloads a Hugging Face model at a pinned commit, allowing only safetensors, JSON and text files, and checks local snapshot directories the same way. |

`core/__init__.py` has no re-exports. Import names from their modules, for example
`from banhammer.core.seeding import Seeder`.

## Diagram

The arrows show the imports between the `core` modules and the main places that use them. The
diagram lists only the modules that exist today.

```mermaid
flowchart LR
    subgraph core
        constants
        errors
        settings
        seeding
        device
        stage_runtime
        union_find
        sanctions
        text
        atomic_write
        model_snapshot
    end

    settings --> constants
    sanctions --> constants
    sanctions --> settings
    sanctions --> text
    text --> constants
    settings --> errors
    seeding --> constants
    model_snapshot --> constants
    model_snapshot --> errors
    union_find --> errors
    stage_runtime --> settings
    stage_runtime --> seeding
    stage_runtime --> device
    stage_runtime --> constants

    settings -. "ParamsFile, StageParams" .-> stages[stages/ and the rules/ and messages/ stage classes]
    seeding -. "Seeder" .-> stages
    stage_runtime -. "start_stage, seed_and_select_device" .-> stages
    union_find -. "UnionFind" .-> stages
    atomic_write -. "atomic_destination" .-> stages
    model_snapshot -. "download_snapshot" .-> embeddings[embeddings/]
    sanctions -. "Sanction, SanctionLadderSpec" .-> policy[other subpackages]
    constants -. "Verdict, Language" .-> policy
```

## Configuration

`core` reads the `core` section of `params.yaml`. `SeedSettings` holds the seed, which every stage
reads. `CoreSettings` adds the two directories and is used where a stage needs all three keys.

| Key | Type | Used by | Notes |
|---|---|---|---|
| `core.seed` | integer, `0` to `2**63 - 1` | `Seeder` | Base seed for every random stream (H12). |
| `core.data_dir` | path | pipeline stages | Root of the DVC-tracked data (H7). |
| `core.models_dir` | path | pipeline stages | Root of model snapshots. |

The `core` section has no defaults. A missing key fails validation with `SettingsError`
(`src/banhammer/core/settings.py`). The `embedder` section is not part of `core`; it is read by
the `embeddings` subpackage (see [embeddings](../embeddings/README.md)).

## Design notes

- **Settings have no defaults.** `SettingsModel` raises `SettingsDefinitionError` when a
  subclass gives a field a default, at class creation. A key left out of `params.yaml` therefore
  fails instead of silently taking a value from code (H7).
- **Seeds are per stream.** `Seeder.numpy_generator` and `Seeder.torch_generator` derive each
  stream from the seed and a SHA-256 hash of its name, so a split and a bootstrap that use
  different names never share random numbers. The same seed and name always give the same draws.
- **Union-find ids are stable.** `UnionFind` rejects subclasses such as `bool` and NumPy
  integers, because they break the smallest-key rule. Convert keys to plain `int` first.
- **Writes are atomic.** `atomic_destination` leaves the old file in place if the block raises.
  A hard kill can leave a `.tmp` file behind, and DVC clears stage outputs before a run.

## Running the tests

| Machine | Command |
|---|---|
| Any machine, no GPU | `uv run pytest -m "not gpu and not integration" tests/core` |
| GPU box, inside the `work` container | `docker compose --profile train run --rm work uv run pytest -m "not integration" tests/core` |

The `gpu` marker is used once in `tests/core/test_seeding.py`. The `integration` marker is not
used in `tests/core`. Unit tests make no network calls, so `model_snapshot` tests replace the
download. Run `uv run ruff check src/banhammer/core` and `uv run mypy src` before committing.

## Safety notes

- **One download path.** Every Hugging Face download goes through `download_snapshot`. It
  requires a full 40-character lowercase commit hash, so a branch or tag cannot move the
  weights. It fetches only `*.safetensors`, `*.json` and `*.txt` files (H14, H16).
- **Pickles are rejected.** `verify_snapshot` fails on any file outside those patterns, including
  a stale `*.bin` from an earlier download. It also rejects symlinks to directories, because
  their contents would not be checked.
- **Local snapshots are checked too.** Code that loads a model from a directory calls
  `verify_snapshot` first. `SentenceTransformerEmbedder` does this, so a hand-made directory
  cannot skip the check.
- **No environment reads.** `params.yaml` is the only source of tunables. Secrets come from
  environment variables and never from `core.settings` (H14).

## See also

- [Embeddings](../embeddings/README.md): the first subpackage above `core`, and the main user of `model_snapshot`.
- [AGENTS.md](../../../AGENTS.md): code rules H1 to H16, including the layering and the import contracts.
- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D4 (configuration in `params.yaml`) and D28 (data contracts).
