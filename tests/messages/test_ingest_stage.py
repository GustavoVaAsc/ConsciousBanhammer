from pathlib import Path

import polars as pl

from banhammer.messages import IngestReport, IngestStage, MessageStore, SelectedServer
from message_frames import raw_frame

LICENSE = "cc-by-4.0"
SERVERS = (SelectedServer(file_name="1.json", locale="es-ES", size_bytes=10),)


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
    assert IngestStage(FrameAdapter(frame), store, SERVERS, LICENSE).run() == 2
    assert store.read_raw().collect().equals(frame)
    assert store.read_ingest_report().rows == 2


def test_the_report_records_the_server_files_and_the_licence_of_the_source(tmp_path: Path) -> None:
    store = MessageStore(tmp_path)
    frame = raw_frame([{"message_id": "x:1"}])
    IngestStage(FrameAdapter(frame), store, SERVERS, LICENSE).run()
    report = store.read_ingest_report()
    assert report.servers == SERVERS
    assert report.license == LICENSE
