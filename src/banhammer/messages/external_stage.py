"""Stage "enrichment_external": fetch the open labelled sets and draw their messages (D44)."""

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.core.seeding import Seeder
from banhammer.messages.constants import (
    EXTERNAL_ID_PREFIX,
    EXTERNAL_MANIFEST_FILE_NAME,
    EXTERNAL_MESSAGES_FILE_NAME,
    EXTERNAL_SELECTION_STREAM,
    ID_SEPARATOR,
    EnrichedColumn,
    EnrichmentSource,
    ExternalField,
    ExternalSet,
    IdKind,
    MiningColumn,
)
from banhammer.messages.errors import IdsOnlyFileError
from banhammer.messages.external_adapter import ExternalSetAdapter
from banhammer.messages.external_download import ExternalDownloader
from banhammer.messages.external_records import (
    ExternalManifest,
    ExternalMessagesSchema,
    FileProvenance,
    SetProvenance,
)
from banhammer.messages.external_sampler import ExternalSampler
from banhammer.messages.external_settings import ExternalSetSettings, ExternalSettings
from banhammer.messages.opaque_ids import opaque_id
from banhammer.messages.schemas import validate_frame
from banhammer.messages.text_screen import TextScreen

logger = logging.getLogger(__name__)

AI_CHANNEL_SUFFIX = "ai"
MESSAGE_SCHEMA = {
    "message_id": pl.String,
    "source": pl.String,
    "channel_id": pl.String,
    "text": pl.String,
    "language": pl.String,
    EnrichedColumn.TRAINING_ONLY: pl.Boolean,
    EnrichedColumn.DRAW_PROBABILITY: pl.Float64,
}
DROPPED_IDS_ONLY = "ids_only"


class ExternalStore:
    """The directory of the external artifacts: the drawn messages and the manifest."""

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    def write(self, messages: pl.DataFrame, manifest: ExternalManifest) -> None:
        """Validate and write the messages, then the manifest, so the manifest comes last."""
        validated = validate_frame(ExternalMessagesSchema, messages)
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._directory / EXTERNAL_MESSAGES_FILE_NAME) as temporary:
            validated.write_parquet(temporary)
        with atomic_destination(self._directory / EXTERNAL_MANIFEST_FILE_NAME) as temporary:
            temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def read_messages(self) -> pl.DataFrame:
        """Read the drawn messages back, validated."""
        frame = pl.read_parquet(self._directory / EXTERNAL_MESSAGES_FILE_NAME)
        return validate_frame(ExternalMessagesSchema, frame)

    def read_manifest(self) -> ExternalManifest:
        """Read the manifest back."""
        text = (self._directory / EXTERNAL_MANIFEST_FILE_NAME).read_text(encoding="utf-8")
        return ExternalManifest.model_validate_json(text)


class ExternalStage:
    """Fetches each set, reads it, draws its messages and writes them with a provenance manifest.

    Ids are hashed like the Discord adapter's: the id of a message and of a thread are replaced
    by `opaque_id` digests, so no source id is written. A set whose file holds no text is left
    out and said so in the manifest. Each set is drawn from a random stream of its own, so adding
    or changing one set never moves the draw of another. The minors guard runs on every set
    before its draw, so the probabilities of the draw are those of the rows that can be drawn.
    """

    def __init__(
        self,
        settings: ExternalSettings,
        downloader: ExternalDownloader,
        store: ExternalStore,
        seeder: Seeder,
        screen: TextScreen,
    ) -> None:
        """Fetch with `downloader`, draw with streams of `seeder`, write to `store`.

        The minors guard of `screen` runs over every row of every set.
        """
        self._settings = settings
        self._downloader = downloader
        self._store = store
        self._seeder = seeder
        self._screen = screen

    def run(self) -> ExternalManifest:
        """Process the four sets in a fixed order and write their messages and the manifest."""
        frames: list[pl.DataFrame] = []
        provenance: list[SetProvenance] = []
        for name, settings in self._settings.sets().items():
            drawn, record = self._process(name, settings)
            provenance.append(record)
            if drawn is not None:
                frames.append(drawn)
        manifest = ExternalManifest(seed=self._seeder.seed, sets=tuple(provenance))
        messages = pl.concat(frames) if frames else pl.DataFrame(schema=MESSAGE_SCHEMA)
        self._store.write(messages, manifest)
        logger.info("drew %d external messages from %d set(s)", messages.height, len(frames))
        return manifest

    def _process(
        self, name: ExternalSet, settings: ExternalSetSettings
    ) -> tuple[pl.DataFrame | None, SetProvenance]:
        paths = self._downloader.fetch(name, settings.files)
        adapter = ExternalSetAdapter(name, settings, self._screen)
        try:
            table = adapter.candidates(paths)
        except IdsOnlyFileError:
            return None, _provenance(name, settings, adapter, SetOutcome({}, DROPPED_IDS_ONLY))
        sampler = ExternalSampler(
            self._seeder.numpy_generator(f"{EXTERNAL_SELECTION_STREAM}.{name.value}")
        )
        chosen = sampler.draw(table, settings.draw)
        texts = adapter.texts(paths, chosen[ExternalField.SOURCE_KEY])
        joined = chosen.join(texts, on=ExternalField.SOURCE_KEY, how="inner", maintain_order="left")
        messages = _messages(name, settings, joined)
        by_source = messages["source"].value_counts()
        drawn = dict(zip(by_source["source"], by_source["count"], strict=True))
        return messages, _provenance(name, settings, adapter, SetOutcome(drawn, None))


@dataclass(frozen=True)
class SetOutcome:
    """What became of one set: the messages drawn by source, and why none."""

    drawn: dict[str, int]
    dropped_reason: str | None


def _provenance(
    name: ExternalSet,
    settings: ExternalSetSettings,
    adapter: ExternalSetAdapter,
    outcome: SetOutcome,
) -> SetProvenance:
    return SetProvenance(
        name=name.value,
        license=settings.license,
        license_note=settings.license_note,
        files=tuple(FileProvenance(name=file.name, sha256=file.sha256) for file in settings.files),
        dropped_reason=outcome.dropped_reason,
        rows=adapter.rows,
        dropped_blank=adapter.dropped_blank,
        dropped_oversize=adapter.dropped_oversize,
        minor_excluded=adapter.minor_excluded,
        unlabelled=adapter.unlabelled,
        dropped_unlabelled=adapter.dropped_unlabelled,
        drawn=outcome.drawn,
    )


def _messages(
    name: ExternalSet, settings: ExternalSetSettings, drawn: pl.DataFrame
) -> pl.DataFrame:
    ai = drawn[ExternalField.AI_GENERATED].to_list()
    threads = drawn[ExternalField.THREAD].to_list()
    return pl.DataFrame(
        {
            "message_id": [_message_id(name, key) for key in drawn[ExternalField.SOURCE_KEY]],
            "source": [_source(name, is_ai).value for is_ai in ai],
            "channel_id": [
                _channel_id(name, thread, is_ai) for thread, is_ai in zip(threads, ai, strict=True)
            ],
            "text": drawn[ExternalField.TEXT],
            "language": [settings.language.value] * drawn.height,
            EnrichedColumn.TRAINING_ONLY: ai,
            EnrichedColumn.DRAW_PROBABILITY: drawn[MiningColumn.DRAW_PROBABILITY],
        },
        schema=MESSAGE_SCHEMA,
    )


def _message_id(name: ExternalSet, key: str) -> str:
    digest = opaque_id(IdKind.EXTERNAL_MESSAGE, f"{name.value}{ID_SEPARATOR}{key}")
    return f"{EXTERNAL_ID_PREFIX}{ID_SEPARATOR}{name.value}{ID_SEPARATOR}{digest}"


def _channel_id(name: ExternalSet, thread: str, is_ai: bool) -> str:
    parts = [
        EXTERNAL_ID_PREFIX,
        name.value,
        opaque_id(IdKind.EXTERNAL_CHANNEL, f"{name.value}{ID_SEPARATOR}{thread}"),
    ]
    if is_ai:
        parts.append(AI_CHANNEL_SUFFIX)
    return ID_SEPARATOR.join(parts)


def _source(name: ExternalSet, is_ai: bool) -> EnrichmentSource:
    if is_ai:
        return EnrichmentSource.CLANDESTINO_AI
    return EnrichmentSource(name.value)
