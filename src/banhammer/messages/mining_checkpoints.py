"""Per-chunk checkpoints of the mining run, so an interrupted run resumes where it stopped (D44)."""

from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.messages.constants import (
    MINING_CHUNKS_DIRECTORY,
    MINING_FINGERPRINT_FILE_NAME,
)
from banhammer.messages.mining_miner import MinedChunk
from banhammer.messages.mining_records import ChunkStats

CANDIDATES_SUFFIX = ".parquet"
STATS_SUFFIX = ".json"


class ChunkCheckpoints:
    """The candidates and counts of each scored chunk, kept in a directory under the output.

    A chunk is complete once its counts file exists, which is written after its candidates. The
    directory holds a fingerprint of everything that decides a chunk's scores (the model, the
    inputs, the thresholds and the chunk size); a run with another fingerprint discards the old
    chunks and scores again, so a checkpoint is never reused under other settings. Chunks hold ids
    and scores only, no text.
    """

    def __init__(self, output_dir: Path, fingerprint: str) -> None:
        """Keep the chunks of a run with this `fingerprint` under `output_dir`."""
        self._directory = output_dir / MINING_CHUNKS_DIRECTORY
        self._fingerprint = fingerprint

    def prepare(self) -> int:
        """Create the directory, drop the chunks of another fingerprint, and count those kept."""
        self._directory.mkdir(parents=True, exist_ok=True)
        marker = self._directory / MINING_FINGERPRINT_FILE_NAME
        if marker.is_file() and marker.read_text(encoding="utf-8") == self._fingerprint:
            return sum(1 for _ in self._directory.glob(f"*{STATS_SUFFIX}"))
        for stale in self._directory.iterdir():
            stale.unlink()
        with atomic_destination(marker) as temporary:
            temporary.write_text(self._fingerprint, encoding="utf-8")
        return 0

    def read(self, index: int) -> MinedChunk | None:
        """The chunk `index` as an earlier run left it, or None when it is not complete."""
        stats_path = self._path(index, STATS_SUFFIX)
        if not stats_path.is_file():
            return None
        stats = ChunkStats.model_validate_json(stats_path.read_text(encoding="utf-8"))
        return MinedChunk(pl.read_parquet(self._path(index, CANDIDATES_SUFFIX)), stats)

    def write(self, chunk: MinedChunk) -> None:
        """Write the candidates of `chunk`, then its counts, so a half-written chunk is redone."""
        index = chunk.stats.index
        with atomic_destination(self._path(index, CANDIDATES_SUFFIX)) as temporary:
            chunk.candidates.write_parquet(temporary)
        with atomic_destination(self._path(index, STATS_SUFFIX)) as temporary:
            temporary.write_text(chunk.stats.model_dump_json(), encoding="utf-8")

    def _path(self, index: int, suffix: str) -> Path:
        return self._directory / f"chunk_{index:06d}{suffix}"
