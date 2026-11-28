import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.errors import SettingsError
from banhammer.embeddings import SentenceTransformerEmbedder
from banhammer.messages import (
    CALIBRATION_FILE_NAME,
    MESSAGES_SECTION,
    MessagesSchema,
    MessageStore,
    validate_frame,
)
from banhammer.stages import messages_build, messages_ingest
from dedup_corpus import E1, E2, E3, S1, S2, S3, VECTORS, CorpusDetector
from embedder_double import FakeEmbedder
from messages_params import PINNED

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXTS = [E1, E2, E3, S1, S2, S3]


def params_document() -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    return document


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    document = params_document()
    document[MESSAGES_SECTION]["source"]["revision"] = PINNED
    document[MESSAGES_SECTION] |= {"raw_dir": "raw", "output_dir": "out"}
    document[MESSAGES_SECTION]["dedup"]["chunk_size"] = 4
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def source_file(directory: Path) -> Path:
    rows = {
        "id": list(range(1, len(TEXTS) + 1)),
        "channel_id": [10, 10, 10, 11, 11, 11],
        "reference_id": [None, 1, None, None, 4, 5],
        "timestamp": [f"2025-02-01T10:0{i}:00Z" for i in range(len(TEXTS))],
        "content": [f"<@123456> {TEXTS[0]}", *TEXTS[1:]],
        "is_bot": [False] * len(TEXTS),
        "author_id": list(range(100, 100 + len(TEXTS))),
    }
    path = directory / "part-0.parquet"
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_ingest_then_build_write_the_boundary_manifest_and_calibration_set(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    file = source_file(workspace)

    def download(source: object, target: object) -> list[Path]:
        return [file]

    def load_embedder(settings: object, device: object) -> FakeEmbedder:
        return FakeEmbedder(VECTORS)

    def build_detector(languages: object) -> CorpusDetector:
        return CorpusDetector()

    monkeypatch.setattr(messages_ingest, "download_source", download)
    monkeypatch.setattr(SentenceTransformerEmbedder, "from_hub", load_embedder)
    monkeypatch.setattr(messages_build, "LinguaLanguageDetector", build_detector)

    messages_ingest.main()
    store = MessageStore(workspace / "out")
    raw = store.read_raw().collect().sort("message_id")
    assert raw.height == len(TEXTS)
    assert raw["text"][0] == f"<@user> {TEXTS[0]}"
    assert store.read_ingest_report().mentions_replaced["<@user>"] == 1

    messages_build.main()
    messages = validate_frame(MessagesSchema, store.read_messages().collect())
    assert messages.height == len(TEXTS)
    assert store.read_manifest().counts.raw == len(TEXTS)
    assert store.read_manifest().ingest.rows == len(TEXTS)
    assert (workspace / "out" / CALIBRATION_FILE_NAME).is_file()
    assert messages["context_source"].to_list().count("reply_link") == 3
    assert caplog.records
    assert not [text for text in TEXTS if text in caplog.text]


@pytest.mark.parametrize("stage", [messages_ingest, messages_build])
def test_the_repository_params_stop_the_stage_until_the_dataset_revision_is_pinned(
    stage: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    if params_document()[MESSAGES_SECTION]["source"]["revision"] != "0" * 40:
        return
    monkeypatch.chdir(REPO_ROOT)
    with pytest.raises(SettingsError, match="revision not pinned"):
        stage.main()
