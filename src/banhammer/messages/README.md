# messages

`messages` is the S2 step of the project: it turns a public Discord dataset
(`fvdfs41/Discord-Unveiled`) into the message pool that the pairing and labeling steps read. It
removes what the project cannot use (blank text, bot posts, very long posts), pseudonymizes the
mentions and the raw ids, tags each message with its language,
samples the pool with a fixed cap, and groups the duplicates (proposal 4.6, D13, D19).

The package sits in the pipeline layer. It imports only `core` and `embeddings`, which the
import-linter contract in `pyproject.toml` enforces. The DVC entry points are in
[stages](../stages/README.md): `messages_ingest` and `messages_build`.

## Contents

- [Data flow](#data-flow)
- [Modules](#modules)
- [Configuration](#configuration)
- [Server selection](#server-selection)
- [Pseudonymization and dropped rows](#pseudonymization-and-dropped-rows)
- [Time limits on the hub](#time-limits-on-the-hub)
- [Running the tests](#running-the-tests)
- [Privacy and safety notes](#privacy-and-safety-notes)
- [See also](#see-also)

## Data flow

The work splits into two stages. Ingest draws a selection of the dataset's server files, downloads
them and writes the raw messages. Build samples, filters and groups them.

```mermaid
flowchart TD
    hub["Hugging Face dataset<br/>fvdfs41/Discord-Unveiled, pinned revision"] --> fetch["SourceFetcher<br/>servers.json, file sizes, ServerSelector, download_source"]
    fetch --> adapter["DiscordUnveiledAdapter<br/>stream JSON Lines, keep six fields, hash ids, pseudonymize, UTC timestamps"]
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
| `source_download.py` | `download_source` | Fetches the named files of the dataset at the pinned commit, one at a time with `hf_hub_download` over plain HTTP, under an absolute deadline checked between files. `disable_xet` switches the process to plain HTTP, and `download_source` refuses to run before it. The commit must be a full hash, so a branch or tag cannot reach the hub. Names must be plain file names, no path or pattern. Files already on disk that were not requested are left alone and not returned. |
| `source_listing.py` | `list_file_sizes` | The size of every file of the dataset at the pinned commit, from the hub's tree listing, under a wall-clock limit. The caller must end the process if it times out. |
| `hub_deadline.py` | `call_within` | Runs the one call the hub library leaves without a timeout, the tree listing, in a daemon thread and fails when it exceeds a limit (see [Time limits](#time-limits-on-the-hub)). |
| `server_index.py` | `ServerRecord`, `read_server_index` | Reads `servers.json`, keeping only each server's id and `preferred_locale`. An id must be digits, because it becomes a file name and a download pattern. |
| `server_selection.py` | `ServerSelector`, `SelectedServer` | Pure, seeded choice of the server files to download (see [Server selection](#server-selection)). |
| `source_fetcher.py` | `SourceFetcher`, `FetchedSource` | Lists the sizes, downloads the index (refused if it is above `MAX_INDEX_BYTES` on the hub), selects, and downloads only the chosen files. |
| `opaque_ids.py` | `opaque_id` | The unkeyed SHA-256 digest (16 hex characters) that replaces a raw channel or server id. |
| `text_cleaning.py` | `clean_text`, `dedup_key` | Stateless text cleaning for language identification, embedding and duplicate keys: removes code blocks, URLs, mentions and emoji, applies NFKC and collapses whitespace. |
| `polars_guard.py` | `hidden_polars_errors` | Context manager that re-raises polars errors without their text, because polars messages can quote data values (H12). |
| `discord_unveiled_adapter.py` | `DiscordUnveiledAdapter` | Streams the server files (JSON Lines), maps six fields to the raw-message schema, replaces the raw ids, pseudonymizes the text, and counts what it dropped. |
| `source_adapter.py` | `SourceAdapter` (protocol) | What `IngestStage` needs from a source: `scan` and `report`. |
| `ingest_stage.py` | `IngestStage` | Stage class of `messages_ingest`: writes the raw messages and the ingest report. |
| `store.py` | `MessageStore` | Reads and writes the stage files, through the atomic writer in `core`. |
| `language.py` | `LinguaLanguageDetector`, `LanguageFilter`, `LanguageDetector` (protocol), `LanguageResult` | Language identification with lingua, limited to the configured languages and a confidence threshold (D19). |
| `near_duplicates.py` | `NearDuplicateFinder`, `NearDuplicates` | MinHash signatures and an LSH index from `datasketch`, with an exact Jaccard check on the candidates. |
| `translation_candidates.py` | `TranslationCandidateFinder` | Finds cross-language duplicates with LaBSE and `ExactNeighbourSearch` (D13). |
| `duplicate_groups.py` | `DuplicateGrouper`, `DuplicateGroups`, `EdgeCounts` | Joins the exact, near and translation edges with a union-find into groups. |
| `sampling.py` | `ChannelSampler`, `SampleResult` | Draws windows of messages per stratum, up to `max_messages`, with a quota per identified language. |
| `calibration.py` | `CalibrationSetBuilder` | Writes the candidate pairs used to calibrate `translation_threshold` (D13). |
| `pool_builder.py` | `MessagePoolBuilder`, `PoolBuild`, `PoolCounts` | Runs the steps above in order and returns the messages, the manifest and the calibration set. |
| `build_stage.py` | `BuildStage` | Stage class of `messages_build`. |
| `schemas.py` | `RawMessageSchema`, `MessagesSchema`, `validate_frame`, `validate_lazy_data` | The pandera schemas of the boundary and the wrappers that validate a frame without quoting its rows in errors (H12). |
| `manifest.py` | `IngestReport`, `MessagesManifest` | Pydantic records of the ingest report and of the manifest: counts, the selected server files and the source. |
| `pool_builder.py` (also) | `Provenance` | The seed, parameters and source that the manifest records. |
| `settings.py` | `MessagesSettings`, `IngestSettings`, `BuildSettings`, `SourceSettings`, `SelectionSettings`, `LanguageSettings`, `DedupSettings`, `CalibrationSettings`, `SamplingSettings`, `LanguageShare` | The `messages` section of `params.yaml`. `MessagesSettings` joins `IngestSettings` and `BuildSettings`, so the whole section is validated once. Each stage reads only its own view. `BuildSettings` includes `source` for the manifest, but not `raw_dir`. |
| `constants.py` | File names, `MESSAGES_SECTION`, `DropReason`, `MAX_TEXT_CHARS`, the mention patterns | Fixed facts. |
| `errors.py` | `SourceDownloadError`, `SourceFormatError`, `ServerSelectionError`, `MessageSchemaError`, `LanguageDetectionError`, `DeduplicationError`, `SamplingError` | Specific exceptions. |

`messages/__init__.py` re-exports the public names.

## Configuration

All keys are under `messages:` in `params.yaml`, and the two stages read the keys listed in
[stages](../stages/README.md#stages).

| Key | Meaning |
|---|---|
| `messages.source.repo_id`, `messages.source.revision`, `messages.source.license` | The dataset (`fvdfs41/Discord-Unveiled`), its pinned commit and its licence tag, which the manifest records. The all-zero revision is rejected. |
| `messages.source.etag_timeout`, `listing_timeout`, `download_timeout` | The timeout of one hub metadata request; the wall-clock limit of the file listing; and the one overall deadline of the whole download (the index and the chosen files together, counted from the start of `SourceFetcher.fetch`, so it includes the listing), checked before each file, all in seconds (6 hours for the download). |
| `messages.source.selection.locales` | The server `preferred_locale` values to draw from (`es-ES`, `es-419`, `en-US`, `en-GB`). The language of a locale is the part before the `-`. |
| `messages.source.selection.bytes_per_language`, `max_servers_per_language`, `max_file_bytes` | The byte budget and the server count per language, and the largest single file taken. |
| `messages.language.detector_languages`, `min_length`, `confidence`, `mixed_confidence` | The languages lingua may return, the minimum length, and the confidence thresholds (D19, provisional). |
| `messages.dedup.*` | Shingle size, number of MinHash permutations, seed, Jaccard threshold, the LSH recall weight, the translation threshold (D13, provisional), the candidate floor and the search parameters `k` and `chunk_size`. |
| `messages.calibration.*` | How many top candidates and how many bands of similarity the calibration set takes, and the half-width of each band. |
| `messages.sampling.max_messages`, `window_size`, `strata` | The cap on the pool, the window length and the number of strata. |
| `messages.sampling.language_share.en`, `es` | The fraction of `max_messages` each language gets; they add up to 1 (0.5 and 0.5: 25,000 each). A share of 0 leaves the language out. See "Language quotas". |
| `messages.sampling.quota_tolerance` | The fraction of a language's quota by which whole windows may push it over (0.02: up to 500 messages over 25,000), for the whole sample. |
| `messages.sampling.max_examined_factor` | Language identification looks at no more than this times `max_messages` messages (10: 500,000). |
| `messages.raw_dir`, `messages.output_dir` | Where the downloaded files and the outputs go. |

The thresholds marked provisional are set on hand-checked samples before a full run: about 300
Discord lines for the language settings and about 200 labelled pairs for `translation_threshold`
(comments in `params.yaml`).

## Language quotas

The pool is balanced by language, not left at the natural mix (about 65% English in the Discord
pool). `max_messages` is split into one quota per language by `language_share`. The English quota
is its share of the cap rounded to the nearest integer (halves to even) and Spanish gets the
rest, so the quotas add up to the cap.

- The quota counts the language `LanguageFilter` identified for each message, which is known only
  after a window is drawn. The server locale is not used. A message tagged mixed counts for its
  top language (`language`), so it takes a place in that quota; the manifest still counts `mixed`.
- Strata are served from the smallest, as before, and each is offered an equal share of what is
  left of each language's quota, of its allowance and of the examination limit. What a stratum
  does not spend passes to the larger strata.
- Within a stratum, windows are drawn in random order from the seeded generator and identified
  in batches that double in size. A window is taken whole, with its kept messages, when at least
  one language in it is still open (some of its stratum share is left) and every language in it
  stays within its allowance. The allowance is `quota_tolerance` of the language's quota,
  floored, for the whole sample, and a stratum may use its equal slice of what is left of it to go
  past its own share of a quota. It is charged only for messages beyond the whole quota
  (`language_overshoot` in the manifest says how many): a stratum that goes past its share gives
  the slice back when the later strata absorb the difference. A
  window that does not fit is skipped and the next one is tried. So a window with a stray
  message of a full language is taken while the other language is still filling, until the
  allowance is spent; a language is never above its quota plus its allowance. The stratum stops
  when no language is open, when its windows run out or at the examination limit.
- Identification looks at no more than `max_examined_factor * max_messages` messages (500,000 at
  the current values), however large the pool. The limit is checked before each batch and the
  last batch is cut to the windows that fit. It is shared out among the strata like the quotas
  (not one global counter), so a stratum short of one language cannot use it up before the larger
  strata are served; the shares add up to the global limit. A stratum that stops there is
  logged and the manifest sets `examined_cap_hit` (not when the windows that fit were enough to
  finish the stratum); what it left unfilled is a shortfall.
  `language_examined_in_drawn_windows` is the number examined.
- A language the pool cannot fill is not made up with the other one. The manifest records
  `language_quota`, `per_language`, `language_shortfall` and `language_overshoot`. A shortfall
  of more than one window is logged as a warning with counts (`language es sampled N of its
  quota of M messages`), a smaller one at INFO level, since it is only the window granularity.

## Server selection

The dataset has about 3,170 files: one JSON Lines file per server, named `<server id>.json`
(from a few KB up to 34.6 GB; the median is 126 MB and 499 of the 2,864 files are above 1 GB), the `empty_<id>.json` placeholders, `README.md` and
`servers.json`, the index with each server's `preferred_locale`. Ingest never downloads all of it.
`ServerSelector` chooses the files from the index and the file sizes of the pinned commit:

1. A server is a candidate when its locale is in `selection.locales`, the Hub has a non-empty
   `<id>.json` for it (so `empty_*` files and servers without a file never qualify), and the file
   is at most `max_file_bytes`.
2. The language of a locale is the part before the `-`, so `es-ES` and `es-419` share the Spanish
   budget, and `en-US` and `en-GB` the English one.
3. Per language, the candidates are put in a random order from the `messages.selection.<language>`
   stream of `core.seed`, so the candidates of one language never change the draw of another, and taken first-fit while the total stays within `bytes_per_language` and the count
   within `max_servers_per_language`. A file that does not fit is skipped, not the end of the draw.
4. A language with no candidate is an error, so the pool cannot silently lose a language, and so
   is an index that lists one server id with two different locales.

The result does not depend on the order of the index or of the listing. The defaults (60 servers
and 8 GB per language, files up to 1 GB) download about 16 GB, 120 server files, and the draw is
unbiased by size apart from the cap. On the pinned commit the candidates are 109 `es-ES`, 10
`es-419`, 1,300 `en-US` and 5 `en-GB` files; for seed 42 the draw is 55 `es-ES`, 5 `es-419` and 60
`en-US` files (other seeds give 114 to 120 files and 15.8 to 16.0 GB). The server locale only steers the download; lingua decides the language of each
message (D19). The chosen files, with locale and size, are written to `ingest_report.json` and
carried into the manifest, together with the commit and the licence tag in the settings.

## Pseudonymization and dropped rows

`DiscordUnveiledAdapter` rewrites the text and the ids before they reach the pool. The rules are in
the adapter's docstring and in `constants.py`:

| In the source | In the pool |
|---|---|
| `<@id>` or `<@!id>` (user mention; hashed hex in this dataset, digits in others) | `<@user>` |
| `<@&id>` (role mention) | `<@role>` |
| `<#id>` (channel mention) | `<#channel>` |
| a Discord user or channel link (`discord.com/users/...`, `discord.com/channels/<id>/...`, and `discord.com/channels/@me/<dm>/...`) | `<discord-link>` |
| a CDN or media URL (`cdn.discordapp.com/avatars/<user>/...`, `.../attachments/<channel>/...`, `media.discordapp.net/...`), with its query string | `<discord-media>` |
| an invite link (`discord.gg/<code>`, `discord.com/invite/<code>`, `discordapp.com/invite/<code>`) | `<discord-invite>` |
| a plain `@word` | unchanged; it is often not a handle |

Field mapping (the adapter reads only these six fields of a message object):

| Source field | Raw-message column |
|---|---|
| `id` (hashed by the dataset) | `message_id` = `discord:<server digest>:<id>` |
| `channel_id` (a raw Discord snowflake) | `channel_id` = `discord:<channel digest>` |
| `message_reference.message_id` | `parent_message_id` = `discord:<server digest>:<id>`, null when absent or empty |
| `timestamp` (ISO 8601 with an offset) | `timestamp`, UTC microseconds |
| `content` | `text`, pseudonymized, null becomes empty |
| `is_bot` | `is_bot` |
| the file name `<server id>.json` | only the server digest in the ids above |

The link, media and invite placeholders replace the whole link, because their paths carry raw user, channel and attachment snowflakes; the invite keeps a placeholder, not a deletion, so a rule against invite links can still see one. Role and channel mentions in this dataset are raw digits (not hashed), unlike user mentions, which is why those patterns stay digit-only: in five real server files (1,933 messages) all 127 user mentions were hashed hex and all 14 role and 144 channel mentions were digits. Those files held 4 invite links and no CDN or media URL in `content` (attachments are a separate field, which is dropped).

Everything else is dropped before anything is written: the author object (pseudonym, avatar,
discriminator), embeds, attachments, components, reactions, `channel_name`, and
`referenced_message`, which repeats another message's text and author. The digests are
`opaque_id` values, an unkeyed SHA-256 prefix of the kind and the raw id, so they are the same on
every run and replies still join inside the pool. A reply joins its parent only inside its own
server file, and two servers can never share a message id. Because the digest is unkeyed it only keeps
raw ids out of the artifact columns: it protects nothing against someone who holds the public
dataset, which lists the same ids, so downstream work must not treat the digests as anonymization.

Rows whose text is longer than `MAX_TEXT_CHARS` (4000 characters) are dropped, and the ingest
report counts them as `dropped_oversize`. Rows with no text (embed-only messages) are kept here;
the build stage counts and drops them as `dropped_empty`, and bot messages as `dropped_bot`. The
report also counts the mentions replaced per placeholder, for example `{"<@user>": 12}`
(`manifest.py`). A malformed JSON line or an unparseable timestamp fails the stage; it is not
dropped silently (`SourceFormatError`, which names the polars error class and the position of the
failing file, or the column and a count, never a value). The one exception is a server file whose
last line was cut short by an interrupted write: polars cannot skip it, so such a file is read
line by line, the cut line is dropped, and the report counts it as `dropped_truncated`. More cut
lines than such files fail the stage. Four of the 120 files of the pinned commit end this way.

Ingest reads the JSON twice. `report` makes the first full pass and the write is the second (the
written Parquet is then validated, which is cheap). The report comes first because it counts the
oversize rows and the replaced mentions and fails on an unparseable timestamp, and that has to
happen before anything is written, so a bad file leaves no output. One pass would have to write
first and count after.

The files are scanned lazily with an explicit schema and written through `sink_parquet`, so a file
is streamed and never held in memory (measured: about 0.6 GB of heap for a 0.5 GB and for a 1.1 GB
file alike).

## Time limits on the hub

`huggingface_hub` 2.4.0 sends the paged tree listing (`list_repo_tree`, and the one inside
`snapshot_download`) with `timeout=None`, and a client-level timeout is overridden by that
per-request `None`. The sources are cited in `hub_deadline.py`. So the code does two things:

- **Downloads never use `snapshot_download`.** It fetches through a non-daemon thread pool that
  Python drains at exit, so a download that was given up on would keep running to the end. The
  sizes come from `list_file_sizes` instead, and the files are fetched one at a time with
  `hf_hub_download`, in the calling thread, in a loop that checks one shared deadline
  (`download_timeout`, started in `SourceFetcher.fetch`) before each file. No thread is
  abandoned. Each request is bounded by the library (`etag_timeout` for the metadata request,
  `HF_HUB_DOWNLOAD_TIMEOUT`, 10 s, for each read of the transfer), and the deadline can be
  overrun by at most the transfer of one file (up to 1 GB with the default cap).
- **Downloads use plain HTTP, not Xet.** The dataset is Xet-backed, and `hf_hub_download` would
  hand it to `hf_xet`, which keeps a persistent chunk cache of the raw JSONL (authors and
  `referenced_message` included) under `HF_XET_CACHE`, by default `~/.cache/huggingface/xet`,
  outside `raw_dir`, and whose transfer is not bounded by the per-read timeout above.
  `messages_ingest` calls `disable_xet()` first. `huggingface_hub` reads `HF_HUB_DISABLE_XET`
  into `constants.HF_HUB_DISABLE_XET` at import but checks the constant, not the environment,
  at every download, so setting the constant works whatever was imported earlier and whether the
  stage runs under `dvc repro` or by hand; the variable is set too. `download_source` fails
  closed when the constant is still false. With plain HTTP the library writes inside
  `raw_dir/<revision>` only its `.cache/huggingface` metadata and lock files; a probe download
  of a real server file also showed it writing a small `.agent_harnesses.json` into `HF_HOME`,
  with no Xet cache. Nothing else was observed outside `raw_dir`.
- **The listing runs under a wall-clock limit.** `list_file_sizes` calls `hub_deadline.call_within`
  with `listing_timeout`, which runs the listing in a daemon thread and fails with
  `SourceDownloadError` when it passes. That thread cannot be killed, but it only reads and is a
  daemon, so it does not hold the process open; the caller must end the process after the error
  and not carry on.

A TCP-level timeout was rejected because it would not fire on a server that stays connected and
never answers. The index is refused before it is downloaded when the hub lists it above
`MAX_INDEX_BYTES` (64 MiB; the real file is 9 MB).

## Enrichment (D44)

`MiningStage` scores the human raw messages with six signals (`ToxicitySignal`, `LexiconSignal`,
two `PatternSignal`s, `ScamSignal`, `NeighbourSignal`; each takes its scorer in the constructor),
tiers them (`TierRule`) and draws each tier at random outside the frozen pool (`MiningDesign`).
`MinorSexualGuard` drops messages that join sexual content and minors before any signal sees them;
they are counted and never written. It is a best-effort word-pattern filter that over-flags on purpose (limits: new slang, images,
words only implied; the judge and the skip button of the labelling app stand behind it). It reads
the folded text and its skeleton with word boundaries, the long direct cores on the letters only,
the minor and sexual cores inside spelled-out runs, and an age on the text with every
non-alphanumeric removed and on its words (`GuardText` holds the views); `cp` needs an age or a
request verb within six tokens, and `guard_version()` is part of the fingerprint
of the mining checkpoints, so a change of the guard discards them; the stage checks the selected
messages once more before writing and fails, with a count, if one is flagged. The mining
checkpoints are also keyed on `MessageStore.input_identity()`, the manifest digest and file sizes
of the messages read. `ExternalStage` fetches four open labelled sets, keeps only the
fields the pool needs, hashes their ids like the Discord adapter and records the licence in a
manifest; a repeated source key in a set stops it before the draw, and the downloader refuses any
request, a redirect hop included, that is not https, within a deadline shared by the files of a
set. `EnrichedPoolBuilder` turns both into rows of the messages schema that can join the
frozen pool without changing a frozen row. The runbook is
[docs/enrichment.md](../../../docs/enrichment.md).

### Parallel screening

The minors guard and the pattern signals (lexicon, threat, PII, scam) are Python `re` over folded
views of each text, CPU-bound and on one core. `TextScreen` runs them over a pool of worker
processes and is the one place that does: `MessageMiner` (the guard, the pattern signals and
`refuse_flagged`), `ExternalSetAdapter` (through `ExternalStage`) and `MinorPairScreen` of the
exports take a `TextScreen` where they took a guard. The model signals (`ToxicitySignal`,
`NeighbourSignal`) stay in the calling process, so the miner takes those and the `TextScreen`
takes the others.

- **Same results.** A list is cut into batches of `SCREEN_BATCH_TEXTS` (500) texts, the batches
  are mapped over the pool in order and the results joined in order, so the flags and the scores
  are those of one process, byte for byte; a list of at most one batch, and a count of 0 or 1
  workers, screen in the calling process without a pool. `tests/messages/test_text_screen.py`
  compares the two on the guard's evasion and must-not-flag cases of `test_mining_signals.py` and
  on a few thousand mixed messages.
- **Spawned workers.** The pool uses the `spawn` start method, never `fork`, because the calling
  process may hold torch and CUDA. A worker imports `banhammer.messages` (several seconds, once, and
  about 730 MiB resident), so the compiled patterns, which are module-level, are compiled once per
  worker. The `ScreenKit` (guard, lexicon, scam domains) is sent with each batch of 500 texts: with
  the real lexicons it pickles to about 0.5 MiB, 1% of the time to screen a batch, which keeps the
  workers free of process-global state. The pool starts on the first list that needs it, has no
  more workers than the list has batches, and `close()` stops it (a dead worker closes it too); the
  stages use `contextlib.closing`.
- **Count-only errors.** A worker turns any exception into `ScreeningError`, which names the
  exception type and the batch size and drops the original (`from None`), because an exception
  crosses the process boundary with its arguments and its traceback and one of them may quote a
  text. A dead worker is a `ScreeningError` with the number of texts.
- **Setting.** `screening.workers` in `params.yaml` (`ScreeningSettings`), read by
  `enrichment_mine`, `enrichment_external`, `labeling_pilot_export` and `labeling_dev_export`
  and declared in `dvc.yaml` for each. It is not part of the mining fingerprint: the worker count
  changes the speed and never a flag or a score, and `guard_version()` is untouched.

## Running the tests

| Machine | Command |
|---|---|
| Any machine, no GPU, no network | `uv run pytest -m "not gpu and not integration" tests/messages` |
| GPU box, inside the `work` container | `docker compose --profile train run --rm work uv run pytest -m "not integration" tests/messages` |
| Real dataset and LaBSE (only when asked) | `uv run pytest -m integration tests/messages` |

`tests/messages/test_messages_integration.py` is marked `integration`. One test needs LaBSE and
lingua; the other downloads `servers.json` and the smallest selected server file from the pinned
dataset. The other tests use fixtures built in code and `tests/messages_params.py`, and make no
network calls.

## Privacy and safety notes

- **Research use only.** The Hub tags the dataset CC-BY-4.0, but its paper states no licence and
  Discord says the collection broke its terms. The raw and the processed messages are never
  redistributed, and the DVC remote stays private (see the deviation in
  [doc.md](../../../docs/reviews/architecture/doc.md), and `docs/research/discord-corpora-and-terms.md`
  and `docs/research/hf-discord-replacement.md`).
- **Pseudonymized text and ids only.** The pool holds the placeholders above, not the original
  mentions or links, and digests instead of raw channel and server ids. The one place that names
  server files is `ingest_report.json` (and the manifest that carries it), as provenance.
- **No raw text in logs.** The stages log counts and ids, for example
  "ingested %d raw messages from %d server file(s), ..." (`ingest_stage.py`) and
  "duplicate edges: exact=%d near=%d ..." (`duplicate_groups.py`). Boundary frames are validated
  through `validate_frame`, which reports the check, the column and a count, so a pandera error
  cannot quote a row (H12).
- **Retention of `raw_dir`.** `messages.raw_dir` keeps the downloaded original JSON Lines, with the
  author objects, avatars, embeds and `referenced_message` that the adapter drops, so it is the
  least anonymized thing in the pipeline, and with Xet disabled it is the only copy of the raw
  JSONL the pipeline keeps. It is `persist: true`, not a DVC cache entry, and it is
  needed only while `messages_ingest` runs. Delete it once `raw_messages.parquet` exists and the
  ingest report has been checked (a rerun downloads again), never put it in the DVC remote, and
  keep it on the machine that ran the ingest.
- **Pinned download.** The hub download takes a full commit hash only (`source_download.py`), and
  it fetches only the index and the chosen server files, by exact name.
- **Provenance in the manifest.** `messages_manifest.json` records the seed, the parameters, the
  counts, the selected server files and the source, so a result can be traced to the dataset commit
  and licence tag (H14).

## See also

- [stages](../stages/README.md): the two message stages, their outputs and the commands.
- [core](../core/README.md): `download_snapshot`, `UnionFind` and `atomic_destination`.
- [embeddings](../embeddings/README.md): LaBSE and the exact neighbour search used for translation duplicates.
- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D13 (translation duplicates), D19 (language identification), D28 (data contracts).
- [Proposal](../../../docs/117002029_NLP_PropuestaProyecto.pdf): section 4.6 on dataset terms and anonymization.
