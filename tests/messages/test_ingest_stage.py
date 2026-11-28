from pathlib import Path

import polars as pl

from banhammer.messages import IngestReport, IngestStage, MessageStore
from message_frames import raw_frame


class FrameAdapter:
    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    def scan(self) -> pl.LazyFrame:
        return self._frame.lazy()

    def report(self) -> IngestReport:
        return IngestReport(rows=self._frame.height, dropped_oversize=0, mentions_replaced={})


def test_ingest_accepts_any_source_adapter(tmp_path: Path) -> None:
    frame = raw_frame([{"message_id": "x:1"}, {"message_id": "x:2"}])
    store = MessageStore(tmp_path)
    assert IngestStage(FrameAdapter(frame), store).run() == 2
    assert store.read_raw().collect().equals(frame)
    assert store.read_ingest_report().rows == 2
