"""The manifest written next to the messages boundary: seed, parameters, counts, source."""

from pydantic import BaseModel, ConfigDict

from banhammer.embeddings import EmbedderSettings
from banhammer.messages.server_selection import SelectedServer
from banhammer.messages.settings import BuildSettings


class IngestReport(BaseModel):
    """What ingest did to the source besides mapping columns.

    `rows` is the number of raw messages written, `dropped_oversize` the source rows dropped for
    exceeding `MAX_TEXT_CHARS`, `dropped_truncated` the lines cut short at the end of a source
    file (not records, so not in `rows`), and `mentions_replaced` the number of mentions
    rewritten per placeholder, e.g. `{"<@user>": 12}`. `servers` are the server files the source
    was drawn from, with their locale and size (empty for a source that is not selected by
    server), and `license` the licence tag of the source as it was configured (`None` when not
    recorded).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int
    dropped_oversize: int
    mentions_replaced: dict[str, int]
    dropped_truncated: int = 0
    servers: tuple[SelectedServer, ...] = ()
    license: str | None = None


class PoolCounts(BaseModel):
    """How many messages each step of the pool construction kept and dropped.

    `eligible` is the number of non-blank messages by humans, from which windows are cut;
    `language_examined_in_drawn_windows` is how many of them language identification looked at:
    every message of every drawn window, including windows a stratum did not take because they
    did not fit a language quota. `language_dropped_in_drawn_windows`, keyed by `DropReason`, is how
    many of those it dropped. The per-stratum counts are keyed by channel size decile:
    `eligible_per_stratum` before sampling, `sampled_per_stratum` after. `per_language` is the
    number of sampled messages per identified language, a mixed message counting for its top
    language, `language_quota` what each language was allowed, `language_shortfall` how far below
    its quota each stayed (0 when it filled; the pool is not made up with the other language)
    and `language_overshoot` how far above it, within its allowance (`quota_tolerance`).
    `examined_cap_hit` says that a stratum stopped on its share of the examination limit
    (`max_examined_factor`); `language_examined_in_drawn_windows` is then at most the limit.
    `orphaned_replies` counts sampled messages whose parent is set but not in the output.
    Duplicate-group counts refer to the sample; `group_size_histogram` maps a size bucket to its
    number of groups.
    `near_duplicate_candidates` are the pairs LSH proposed, of which `near_duplicate_edges`
    passed the exact Jaccard check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw: int
    dropped_empty: int
    dropped_bot: int
    eligible: int
    eligible_per_stratum: dict[int, int]
    language_examined_in_drawn_windows: int
    language_dropped_in_drawn_windows: dict[str, int]
    sampled: int
    sampled_per_stratum: dict[int, int]
    per_language: dict[str, int]
    language_quota: dict[str, int]
    language_shortfall: dict[str, int]
    language_overshoot: dict[str, int]
    examined_cap_hit: bool
    mixed: int
    orphaned_replies: int
    duplicate_groups: int
    messages_in_duplicate_groups: int
    max_group_size: int
    group_size_histogram: dict[str, int]
    exact_edges: int
    near_duplicate_candidates: int
    near_duplicate_edges: int
    translation_edges: int


class MessagesManifest(BaseModel):
    """Provenance of one messages build (proposal 4.6: record the seed and a manifest)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    source: str
    source_revision: str
    settings: BuildSettings
    embedder: EmbedderSettings
    ingest: IngestReport
    counts: PoolCounts
