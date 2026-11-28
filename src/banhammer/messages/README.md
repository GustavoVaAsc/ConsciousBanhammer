# messages

`messages` is the S2 step of the project: it turns a public Discord dataset into the message pool
that the pairing and labeling steps read. It removes what the project cannot use (blank text,
bot posts, very long posts), pseudonymizes the mentions, tags each message with its language,
samples the pool with a fixed cap, and groups the duplicates (proposal 4.6, D13, D19).

The package sits in the pipeline layer. It imports only `core` and `embeddings`, which the
import-linter contract in `pyproject.toml` enforces. The DVC entry points are in
[stages](../stages/README.md): `messages_ingest` and `messages_build`.

## Contents

- [Data flow](#data-flow)
- [Modules](#modules)
- [Configuration](#configuration)
- [Pseudonymization and dropped rows](#pseudonymization-and-dropped-rows)
- [Running the tests](#running-the-tests)
- [Privacy and safety notes](#privacy-and-safety-notes)
- [See also](#see-also)

## Data flow

The work splits into two stages. Ingest reads the dataset files and writes the raw messages.
Build samples, filters and groups them.

```mermaid
flowchart TD
    hub["Hugging Face dataset<br/>jef1056/discord-data, pinned revision"] --> download["download_source"]
    download --> adapter["DiscordDataAdapter<br/>select columns, pseudonymize, namespace ids, UTC timestamps"]
    adapter --> ingest["IngestStage"]
    ingest --> raw["raw_messages.parquet<br/>ingest_report.json"]
    raw --> builder["MessagePoolBuilder"]
    builder --> blank["drop blank and bot messages"]
    blank --> sample["ChannelSampler<br/>windows, strata, max_messages"]
    sample --> lang["LanguageFilter<br/>lingua, restricted languages"]
    lang --> dedup["DuplicateGrouper<br/>exact, MinHash/LSH, LaBSE for translations"]
    dedup --> build_out["BuildStage writes"]
    build_out --> messages["messages.parquet<br/>messages_manifest.json<br/>translation_calibration.jsonl"]
```

The builder runs the steps in this order, so duplicate groups form over the sampled messages
only. A group can therefore never be split by sampling, and every `dup_group_id` names a message
in the output (`pool_builder.py`).

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `source_download.py` | `download_source` | Fetches the allowed files of the dataset at the pinned commit. The commit must be a full hash, so a branch or tag cannot reach the hub. |
| `text_cleaning.py` | `clean_text`, `dedup_key` | Stateless text cleaning for language identification, embedding and duplicate keys: removes code blocks, URLs, mentions and emoji, applies NFKC and collapses whitespace. |
| `polars_guard.py` | `hidden_polars_errors` | Context manager that re-raises polars errors without their text, because polars messages can quote data values (H12). |
| `discord_adapter.py` | `DiscordDataAdapter`, `SourceAdapter` (protocol) | Maps the dataset's columns to the raw-message schema, pseudonymizes the text, and counts what it dropped. |
| `ingest_stage.py` | `IngestStage` | Stage class of `messages_ingest`: writes the raw messages and the ingest report. |
| `store.py` | `MessageStore` | Reads and writes the stage files, through the atomic writer in `core`. |
| `language.py` | `LinguaLanguageDetector`, `LanguageFilter`, `LanguageDetector` (protocol), `LanguageResult` | Language identification with lingua, limited to the configured languages and a confidence threshold (D19). |
| `near_duplicates.py` | `NearDuplicateFinder`, `NearDuplicates` | MinHash signatures and an LSH index from `datasketch`, with an exact Jaccard check on the candidates. |
| `translation_candidates.py` | `TranslationCandidateFinder` | Finds cross-language duplicates with LaBSE and `ExactNeighbourSearch` (D13). |
| `duplicate_groups.py` | `DuplicateGrouper`, `DuplicateGroups`, `EdgeCounts` | Joins the exact, near and translation edges with a union-find into groups. |
| `sampling.py` | `ChannelSampler`, `SampleResult` | Draws windows of messages per stratum, up to `max_messages`. |
| `calibration.py` | `CalibrationSetBuilder` | Writes the candidate pairs used to calibrate `translation_threshold` (D13). |
| `pool_builder.py` | `MessagePoolBuilder`, `PoolBuild`, `PoolCounts` | Runs the steps above in order and returns the messages, the manifest and the calibration set. |
| `build_stage.py` | `BuildStage` | Stage class of `messages_build`. |
| `schemas.py` | `RawMessageSchema`, `MessagesSchema`, `validate_frame`, `validate_lazy_data` | The pandera schemas of the boundary and the wrappers that validate a frame without quoting its rows in errors (H12). |
| `manifest.py` | `IngestReport`, `MessagesManifest` | Pydantic records of the ingest report and of the manifest: counts and source. |
| `pool_builder.py` (also) | `Provenance` | The seed, parameters and source that the manifest records. |
| `settings.py` | `MessagesSettings`, `IngestSettings`, `BuildSettings`, `SourceSettings`, `SourceColumns`, `LanguageSettings`, `DedupSettings`, `CalibrationSettings`, `SamplingSettings` | The `messages` section of `params.yaml`. `MessagesSettings` joins `IngestSettings` and `BuildSettings`, so the whole section is validated once. Each stage reads only its own view. `BuildSettings` includes `source` for the manifest, but not `raw_dir`. |
| `constants.py` | File names, `MESSAGES_SECTION`, `DropReason`, `MAX_TEXT_CHARS`, the mention patterns | Fixed facts. |
| `errors.py` | `SourceDownloadError`, `SourceFormatError`, `MessageSchemaError`, `LanguageDetectionError`, `DeduplicationError`, `SamplingError` | Specific exceptions. |

`messages/__init__.py` re-exports the public names.

## Configuration

All keys are under `messages:` in `params.yaml`, and the two stages read the keys listed in
[stages](../stages/README.md#stages).

| Key | Meaning |
|---|---|
| `messages.source.repo_id`, `messages.source.revision` | The dataset (`jef1056/discord-data`) and its pinned commit. The all-zero placeholder is rejected. |
| `messages.source.allow_patterns`, `messages.source.etag_timeout` | The files to download (`*.parquet`) and the timeout of the hub request, in seconds. |
| `messages.source.columns.*` | The dataset's column names for the message id, channel, parent, timestamp, text and bot flag. |
| `messages.language.detector_languages`, `min_length`, `confidence`, `mixed_confidence` | The languages lingua may return, the minimum length, and the confidence thresholds (D19, provisional). |
| `messages.dedup.*` | Shingle size, number of MinHash permutations, seed, Jaccard threshold, the LSH recall weight, the translation threshold (D13, provisional), the candidate floor and the search parameters `k` and `chunk_size`. |
| `messages.calibration.*` | How many top candidates and how many bands of similarity the calibration set takes, and the half-width of each band. |
| `messages.sampling.max_messages`, `window_size`, `strata` | The cap on the pool, the window length and the number of strata. |
| `messages.raw_dir`, `messages.output_dir` | Where the downloaded files and the outputs go. |

The thresholds marked provisional are set on hand-checked samples before a full run: about 300
Discord lines for the language settings and about 200 labelled pairs for `translation_threshold`
(comments in `params.yaml`).

## Pseudonymization and dropped rows

`DiscordDataAdapter` rewrites the text before it reaches the pool. The rules are in the
adapter's docstring and in `constants.py`:

| In the source | In the pool |
|---|---|
| `<@id>` or `<@!id>` (user mention) | `<@user>` |
| `<@&id>` (role mention) | `<@role>` |
| `<#id>` (channel mention) | `<#channel>` |
| a Discord user or channel link (`discord.com/users/...`, `discord.com/channels/...`) | `<discord-link>` |
| a plain `@word` | unchanged; it is often not a handle |

The adapter keeps only the columns named in `messages.source.columns`. Author fields never reach
the pool. Message and parent ids are namespaced with the source prefix, so ids stay unique across
sources (`source_adapter.py`). Timestamps are converted to UTC.

Rows whose text is longer than `MAX_TEXT_CHARS` (4000 characters) are dropped, and the ingest
report counts them as `dropped_oversize`. The report also counts the mentions replaced per
placeholder, for example `{"<@user>": 12}` (`manifest.py`). A value the adapter cannot parse fails
the stage; it is not dropped silently (`SourceFormatError`).

## Running the tests

| Machine | Command |
|---|---|
| Any machine, no GPU, no network | `uv run pytest -m "not gpu and not integration" tests/messages` |
| GPU box, inside the `work` container | `docker compose --profile train run --rm work uv run pytest -m "not integration" tests/messages` |
| Real dataset and LaBSE (only when asked) | `uv run pytest -m integration tests/messages` |

`tests/messages/test_messages_integration.py` is marked `integration`. It needs the pinned
dataset, so it cannot run while the revision is the placeholder. The other tests use fixtures
built in code and `tests/messages_params.py`, and make no network calls.

## Privacy and safety notes

- **Terms first.** The dataset is used only after the terms and anonymization check of proposal
  4.6. The revision stays a placeholder until that check is done (`SourceSettings` rejects it).
- **Pseudonymized text only.** The pool holds the placeholders above, not the original mentions
  or links.
- **No raw text in logs.** The stages log counts and ids, for example
  "ingested %d raw messages, dropped %d oversize, replaced %d mention(s)" (`ingest_stage.py`) and
  "duplicate edges: exact=%d near=%d ..." (`duplicate_groups.py`). Boundary frames are validated
  through `validate_frame`, which reports the check, the column and a count, so a pandera error
  cannot quote a row (H12).
- **Pinned download.** The hub download takes a full commit hash only (`source_download.py`), and
  it fetches only the allowed patterns.
- **Provenance in the manifest.** `messages_manifest.json` records the seed, the parameters, the
  counts and the source, so a result can be traced to the dataset commit (H14).

## See also

- [stages](../stages/README.md): the two message stages, their outputs and the commands.
- [core](../core/README.md): `download_snapshot`, `UnionFind` and `atomic_destination`.
- [embeddings](../embeddings/README.md): LaBSE and the exact neighbour search used for translation duplicates.
- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D13 (translation duplicates), D19 (language identification), D28 (data contracts).
- [Proposal](../../../docs/117002029_NLP_PropuestaProyecto.pdf): section 4.6 on dataset terms and anonymization.
