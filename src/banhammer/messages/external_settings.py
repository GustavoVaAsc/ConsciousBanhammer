"""The `external` section of `params.yaml` (D44): the open labelled sets and how they are drawn.

Each set names its files by URL and sha256, which a run refuses while it is the all-zero
placeholder (`pinned.py`), and the columns of its file, which are facts of the file and were not
known from the real files, which were each read once and checked (counts and schemas only).
"""

from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, HttpUrl, field_validator, model_validator

from banhammer.core.constants import Language
from banhammer.core.settings import SettingsModel
from banhammer.messages.constants import HTTPS_SCHEME, ExternalSet
from banhammer.messages.pinned import PinnedChecksum


class ExternalFile(SettingsModel):
    """One file of a set: where to fetch it, how large it may be and the sha256 it must have.

    The URL must be `https`: a file is fetched over an encrypted channel and checked against its
    pin besides.
    """

    url: HttpUrl
    sha256: PinnedChecksum
    max_bytes: int = Field(gt=0)
    name: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")

    @field_validator("url")
    @classmethod
    def _url_is_https(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != HTTPS_SCHEME:
            message = f"a file is fetched over {HTTPS_SCHEME} only"
            raise ValueError(message)
        return url


class AnnotatorMajority(SettingsModel):
    """A toxicity label derived from the Q1 ratings of the annotators of each sentence.

    `annotators` is the column that holds one record per annotator; the rating is the Q1 field
    (`CLANDESTINO_RATING_FIELD`), a 1 to 5 scale where 1 is not harmful. A rating is harmful at
    `harmful_from` or more and benign at `benign_to` or less. A sentence with at least
    `min_annotators` annotators is toxic (label 1) when more than `min_share` of them rate it
    harmful, not toxic (label 0) when more than `min_share` rate it benign, and has no label
    otherwise.
    """

    annotators: str = Field(min_length=1)
    harmful_from: int
    benign_to: int
    min_annotators: int = Field(gt=0)
    min_share: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def _benign_is_below_harmful(self) -> Self:
        if self.benign_to >= self.harmful_from:
            message = "benign_to must be below harmful_from"
            raise ValueError(message)
        return self


class ExternalColumns(SettingsModel):
    """The columns of a set's files that the adapter reads, null for a column the set lacks.

    `text` is the message text, `source_id` its id in the source, `label` the source's
    toxicity label or score (or `annotator_majority` derives it from per-annotator ratings, never
    both), `thread` the id of the thread or conversation it belongs to, and `ai_generated` the
    column that marks AI-generated rows.
    """

    text: str = Field(min_length=1)
    source_id: str | None
    label: str | None
    annotator_majority: AnnotatorMajority | None
    thread: str | None
    ai_generated: str | None

    @model_validator(mode="after")
    def _one_label_source(self) -> Self:
        if self.label is not None and self.annotator_majority is not None:
            message = "a set has a label column or an annotator majority, not both"
            raise ValueError(message)
        return self


class ExternalDrawSettings(SettingsModel):
    """How many messages of a set are drawn: from those the label calls toxic, and the others.

    A message is toxic at a label of `toxic_from` or more, a label the source gives as a number or
    as 0 and 1. Both draws are simple random samples of their group, so each message has the
    probability `quota / group size` of being drawn, or 1 when the quota covers its group.
    """

    toxic_from: float
    toxic_quota: int = Field(ge=0)
    other_quota: int = Field(ge=0)


class ExternalSetSettings(SettingsModel):
    """One external set: licence, language, files, columns and draw.

    `license_note` records what the licence leaves open, as the manifest must: CLANDESTINO's
    README does not say whether its MIT licence covers the data. `ai_values` are the values of
    the `ai_generated` column that mark an AI-generated row, which is training-only. A set whose
    file holds no text column (only ids) is dropped, never hydrated. `drop_unlabelled` drops the
    rows with no usable label instead of counting them as not toxic.

    Each thread of a set is one channel of the D42 dealing. A set with a `thread` column uses it;
    a set without one is cut into pseudo-threads of `pseudo_thread_rows` rows each, taken by the
    hash of the row's key, so no source order decides which rows share a channel.
    """

    language: Language
    license: str = Field(min_length=1)
    license_note: str | None
    files: tuple[ExternalFile, ...] = Field(min_length=1)
    columns: ExternalColumns
    ai_values: tuple[str, ...]
    drop_unlabelled: bool
    pseudo_thread_rows: int | None = Field(gt=0)
    draw: ExternalDrawSettings

    @model_validator(mode="after")
    def _ai_values_need_an_ai_column(self) -> Self:
        if bool(self.ai_values) != (self.columns.ai_generated is not None):
            message = "ai_values must be given exactly when the set has an ai_generated column"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _threads_come_from_one_source(self) -> Self:
        if (self.columns.thread is None) == (self.pseudo_thread_rows is None):
            message = "a set has a thread column or pseudo_thread_rows, one of the two"
            raise ValueError(message)
        return self


class ExternalLocationSettings(SettingsModel):
    """The one `external` key a downstream stage reads: where the drawn messages are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class DownloadLimits(SettingsModel):
    """The limits of one download: a timeout for each request and a deadline for the whole file."""

    timeout: float = Field(gt=0)
    deadline: float = Field(gt=0)


class ExternalSettings(SettingsModel):
    """The whole `external` section: directories, the download limits and the four sets."""

    raw_dir: Path
    output_dir: Path
    download: DownloadLimits
    civil_comments: ExternalSetSettings
    clandestino: ExternalSetSettings
    toxicity_protests_es: ExternalSetSettings
    haternet: ExternalSetSettings

    def sets(self) -> dict[ExternalSet, ExternalSetSettings]:
        """The four sets, keyed by their name."""
        return {
            ExternalSet.CIVIL_COMMENTS: self.civil_comments,
            ExternalSet.CLANDESTINO: self.clandestino,
            ExternalSet.TOXICITY_PROTESTS_ES: self.toxicity_protests_es,
            ExternalSet.HATERNET: self.haternet,
        }
