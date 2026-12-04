"""The `messages` section of `params.yaml` (S2): source, language ID, dedup and sampling."""

import math
from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from banhammer.core.constants import COMMIT_HASH_PATTERN, Language
from banhammer.core.settings import SettingsModel
from banhammer.messages.constants import FRACTION_EPSILON, UNPINNED_REVISION


class SelectionSettings(SettingsModel):
    """Which server files of the source to download: locales, a size cap, and a budget per language.

    A server is a candidate when its `preferred_locale` is one of `locales` and its file is at
    most `max_file_bytes`. The language of a locale is the part before the first `-`, so `es-ES`
    and `es-419` both count towards `es`. Per language, candidates are drawn in random order
    (seeded by `core.seed`) while the files taken stay within `bytes_per_language` in total and
    `max_servers_per_language` in number.
    """

    locales: tuple[str, ...] = Field(min_length=1)
    bytes_per_language: int = Field(gt=0)
    max_servers_per_language: int = Field(gt=0)
    max_file_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def _require_distinct_non_empty_locales(self) -> Self:
        if len(set(self.locales)) != len(self.locales) or not all(self.locales):
            message = "locales must be non-empty and must not repeat a code"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_a_file_to_fit_the_budget(self) -> Self:
        if self.max_file_bytes > self.bytes_per_language:
            message = "max_file_bytes must not exceed bytes_per_language"
            raise ValueError(message)
        return self


class SourceSettings(SettingsModel):
    """The dataset to ingest: Hub id, pinned commit, licence, time limits and the files to fetch.

    `etag_timeout` bounds one metadata request. `listing_timeout` is the wall-clock limit of the
    file listing (`hub_deadline`). `download_timeout` is one overall deadline for the index and the
    chosen files together, counted from the start of the fetch and checked before each file, so a
    download overruns it by at most one file's transfer. All three are in seconds.
    """

    repo_id: str = Field(min_length=1)
    revision: str = Field(pattern=COMMIT_HASH_PATTERN)
    license: str = Field(min_length=1)
    etag_timeout: float = Field(gt=0)
    listing_timeout: float = Field(gt=0)
    download_timeout: float = Field(gt=0)
    selection: SelectionSettings

    @model_validator(mode="after")
    def _require_a_pinned_revision(self) -> Self:
        if self.revision == UNPINNED_REVISION:
            message = (
                f"revision not pinned: {self.repo_id} still has the all-zero placeholder, "
                "set the dataset commit hash in params.yaml"
            )
            raise ValueError(message)
        return self


class LanguageSettings(SettingsModel):
    """Language identification (D19): detector set, minimum length and the two confidences.

    `confidence` is c, the least confidence of the top language; `mixed_confidence` is c2, the
    confidence of the other of English and Spanish from which a message is tagged mixed.
    """

    detector_languages: tuple[str, ...] = Field(min_length=2)
    min_length: int = Field(gt=0)
    confidence: float = Field(gt=0, le=1)
    mixed_confidence: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _require_kept_languages(self) -> Self:
        missing = [code for code in Language if code not in self.detector_languages]
        if missing:
            message = f"detector_languages must include {', '.join(missing)}"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_distinct_codes(self) -> Self:
        if len(set(self.detector_languages)) != len(self.detector_languages):
            message = "detector_languages must not repeat a code"
            raise ValueError(message)
        return self


class DedupSettings(SettingsModel):
    """Duplicate detection (D13, D14): MinHash threshold t1, translation threshold t2, search.

    `lsh_recall_weight` is the weight given to missed pairs, against `1 - lsh_recall_weight` for
    false candidates, when LSH bands and rows are chosen for `jaccard_threshold`; candidates are
    verified with the exact Jaccard, so a false candidate only costs time. `minhash_seed` seeds
    the hash permutations; `max_group_size_warning` is the group size above which a warning
    with the size is logged.
    """

    shingle_size: int = Field(gt=0)
    num_perm: int = Field(gt=0)
    minhash_seed: int = Field(ge=0)
    lsh_recall_weight: float = Field(gt=0, lt=1)
    jaccard_threshold: float = Field(gt=0, le=1)
    translation_threshold: float = Field(gt=-1, le=1)
    candidate_floor: float = Field(gt=-1, le=1)
    k: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    max_group_size_warning: int = Field(gt=0)

    @model_validator(mode="after")
    def _floor_not_above_threshold(self) -> Self:
        if self.candidate_floor > self.translation_threshold:
            message = "candidate_floor must not exceed translation_threshold"
            raise ValueError(message)
        return self


class CalibrationSettings(SettingsModel):
    """Size of the human calibration set for t2: the top pairs plus a band around t2."""

    top_count: int = Field(ge=0)
    band_count: int = Field(ge=0)
    band_half_width: float = Field(gt=0, lt=2)


class LanguageShare(SettingsModel):
    """The fraction of `max_messages` each language gets; the fractions add up to 1.

    A language with a share of 0 is left out of the pool.
    """

    en: float = Field(ge=0, le=1)
    es: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _require_shares_to_add_up_to_one(self) -> Self:
        if not math.isclose(self.en + self.es, 1.0, abs_tol=FRACTION_EPSILON):
            message = f"language shares must add up to 1, got {self.en} + {self.es}"
            raise ValueError(message)
        return self


class SamplingSettings(SettingsModel):
    """Sampling plan (proposal 4.6): cap, window length, strata, language shares and limits.

    `language_share` splits `max_messages` into a quota per language, counted on the language
    identified for each message (see `language_quotas`). `quota_tolerance` is the fraction of a
    language's quota by which whole windows may push it over (see `language_allowances`).
    Language identification looks at no more than `max_examined_factor * max_messages` messages.
    """

    max_messages: int = Field(gt=0)
    window_size: int = Field(gt=0)
    strata: int = Field(gt=0)
    language_share: LanguageShare
    quota_tolerance: float = Field(ge=0, lt=1)
    max_examined_factor: int = Field(gt=0)

    def language_quotas(self) -> dict[str, int]:
        """The number of messages each language may have, adding up to exactly `max_messages`.

        The English quota is `max_messages` times its share, rounded to the nearest integer
        (halves to even); Spanish takes the remainder, so rounding never moves the total.
        """
        english = round(self.max_messages * self.language_share.en)
        return {Language.EN.value: english, Language.ES.value: self.max_messages - english}

    def language_allowances(self) -> dict[str, int]:
        """How far over its quota each language may end up: `quota_tolerance` of it, floored."""
        return {
            language: math.floor(self.quota_tolerance * quota + FRACTION_EPSILON)
            for language, quota in self.language_quotas().items()
        }

    def max_examined(self) -> int:
        """The most messages language identification may look at over the whole sample."""
        return self.max_examined_factor * self.max_messages

    @model_validator(mode="after")
    def _share_holds_a_window(self) -> Self:
        smallest = min((quota for quota in self.language_quotas().values() if quota > 0), default=0)
        if smallest // self.strata < self.window_size:
            message = (
                f"the smallest language quota // strata ({smallest // self.strata}) must be at "
                f"least window_size ({self.window_size}), or a stratum's share of a language "
                "cannot hold one window"
            )
            raise ValueError(message)
        return self


class IngestSettings(SettingsModel):
    """The `messages` keys the ingest stage reads: where it downloads and writes, and the source.

    The view ignores the keys it does not name, so ingest depends only on the keys it reads;
    `MessagesSettings` joins it with `BuildSettings` and rejects unknown keys.
    """

    model_config = ConfigDict(extra="ignore")

    raw_dir: Path
    output_dir: Path
    source: SourceSettings


class BuildSettings(SettingsModel):
    """The `messages` keys the build stage reads: where the raw messages are, the source, the plan.

    The source is read for the manifest only. `raw_dir`, where ingest downloads, is not read, so
    moving the download directory does not rebuild the pool.
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    source: SourceSettings
    language: LanguageSettings
    dedup: DedupSettings
    calibration: CalibrationSettings
    sampling: SamplingSettings


class PoolEnrichmentSettings(SettingsModel):
    """The `messages` keys the enrichment build reads: where the pool is and how to group it.

    New messages are identified for language and grouped for duplicates as the pool's were, so
    the build reads the same `language` and `dedup` keys as `messages_build`.
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    language: LanguageSettings
    dedup: DedupSettings


class MessagesLocationSettings(SettingsModel):
    """The one `messages` key a downstream stage reads: where the messages artifacts are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class MessagesSettings(IngestSettings, BuildSettings):
    """The whole `messages` section of `params.yaml`: the join of the two stage views."""

    model_config = ConfigDict(extra="forbid")
