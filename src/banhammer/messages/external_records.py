"""The schema of the external messages and the provenance manifest of the external sets (D44)."""

import pandera.polars as pa
from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import Language
from banhammer.messages.constants import EnrichmentSource
from banhammer.messages.schemas import NON_EMPTY

EXTERNAL_SOURCES = [
    source.value
    for source in EnrichmentSource
    if source not in {EnrichmentSource.RANDOM, EnrichmentSource.MINED}
]


class ExternalMessagesSchema(pa.DataFrameModel):
    """One row per drawn external message: hashed ids, text, language and its draw (D44).

    `channel_id` is the set, or the thread of the set, as one channel for the D42 dealing.
    `training_only` marks the AI-generated rows, which are never tested. `draw_probability` is the
    probability that the message was drawn from its set, its group in the set being drawn by
    simple random sampling; it is relative to the set and says nothing across sets.
    """

    message_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    source: str = pa.Field(isin=EXTERNAL_SOURCES)
    channel_id: str = pa.Field(str_length=NON_EMPTY)
    text: str = pa.Field(str_length=NON_EMPTY)
    language: str = pa.Field(isin=[language.value for language in Language])
    training_only: bool
    draw_probability: float = pa.Field(gt=0, le=1)

    class Config:
        """Strict columns, so no source field beyond these can slip through."""

        strict = True


class FileProvenance(BaseModel):
    """A file of a set as it was read: its name and the sha256 it was checked against."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    sha256: str


class SetProvenance(BaseModel):
    """What the manifest records about one external set.

    `license_note` carries what the licence leaves open (CLANDESTINO's README does not say
    whether its MIT licence covers the data). `dropped_reason` is set when the set contributed
    nothing, as HaterNet does when its file holds ids and no text. The counts are the rows read,
    the rows dropped for blank or oversize text, the rows the minors guard dropped, the rows with
    no usable label (`dropped_unlabelled` of them dropped, the others counted as not toxic) and
    the rows drawn, per source.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    license: str
    license_note: str | None
    files: tuple[FileProvenance, ...]
    dropped_reason: str | None
    rows: int
    dropped_blank: int
    dropped_oversize: int
    minor_excluded: int
    unlabelled: int
    dropped_unlabelled: int
    drawn: dict[str, int]


class ExternalManifest(BaseModel):
    """Provenance of one external run: the seed and each set's provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    sets: tuple[SetProvenance, ...]
