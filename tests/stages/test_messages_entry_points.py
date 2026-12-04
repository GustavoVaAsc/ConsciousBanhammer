import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from huggingface_hub import constants as hub_constants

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
    monkeypatch.setattr(hub_constants, "HF_HUB_DISABLE_XET", False)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    monkeypatch.delenv("HF_HUB_DISABLE_XET")
    return tmp_path


SPANISH_SERVER = "111"
ENGLISH_SERVER = "222"
INDEX = [
    {"id": SPANISH_SERVER, "preferred_locale": "es-ES", "name": "uno"},
    {"id": ENGLISH_SERVER, "preferred_locale": "en-US", "name": "dos"},
    {"id": "333", "preferred_locale": "ru", "name": "tres"},
]
FILE_SIZES = {
    "servers.json": 500,
    "111.json": 1000,
    "222.json": 1000,
    "333.json": 1000,
    "empty_444.json": 2,
}


def server_lines(texts: list[str], channel_base: int) -> str:
    rows = [
        {
            "id": f"{channel_base + index:012x}",
            "channel_id": str(channel_base),
            "timestamp": f"2025-02-01T10:0{index}:00.000000+00:00",
            "content": text,
            "is_bot": False,
            "author": {"id": "aaaaaaaaaaaa", "username": "pseudonym"},
        }
        | (
            {"message_reference": {"message_id": f"{channel_base + index - 1:012x}"}}
            if index
            else {}
        )
        for index, text in enumerate(texts)
    ]
    return "\n".join(json.dumps(row) for row in rows) + "\n"


class FakeHub:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.patterns: list[list[str]] = []

    def download(
        self, source: object, target: Path, patterns: list[str], timeout: float
    ) -> list[Path]:
        self.patterns.append(list(patterns))
        assert target == self.directory
        contents = {
            "servers.json": json.dumps(INDEX),
            "111.json": server_lines([f"<@3a5b7a3f6f7d> {TEXTS[3]}", *TEXTS[4:]], 10),
            "222.json": server_lines(TEXTS[:3], 20),
        }
        self.directory.mkdir(exist_ok=True)
        for name in patterns:
            (self.directory / name).write_text(contents[name], encoding="utf-8")
        return [self.directory / name for name in patterns]

    def sizes(self, source: object) -> dict[str, int]:
        return FILE_SIZES


def test_ingest_then_build_write_the_boundary_manifest_and_calibration_set(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    hub = FakeHub(Path("raw"))

    def load_embedder(settings: object, device: object) -> FakeEmbedder:
        return FakeEmbedder(VECTORS)

    def build_detector(languages: object) -> CorpusDetector:
        return CorpusDetector()

    monkeypatch.setattr("banhammer.messages.source_fetcher.download_source", hub.download)
    monkeypatch.setattr("banhammer.messages.source_fetcher.list_file_sizes", hub.sizes)
    monkeypatch.setattr(SentenceTransformerEmbedder, "from_hub", load_embedder)
    monkeypatch.setattr(messages_build, "LinguaLanguageDetector", build_detector)

    messages_ingest.main()
    assert hub_constants.HF_HUB_DISABLE_XET is True
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
    assert hub.patterns == [["servers.json"], ["111.json", "222.json"]]
    store = MessageStore(workspace / "out")
    raw = store.read_raw().collect()
    assert raw.height == len(TEXTS)
    assert f"<@user> {TEXTS[3]}" in raw["text"].to_list()
    assert not {"10", "20", SPANISH_SERVER, ENGLISH_SERVER} & set(raw["channel_id"])
    report = store.read_ingest_report()
    assert report.mentions_replaced["<@user>"] == 1
    assert report.license == "CC-BY-4.0"
    assert [server.file_name for server in report.servers] == ["111.json", "222.json"]

    messages_build.main()
    messages = validate_frame(MessagesSchema, store.read_messages().collect())
    assert messages.height == len(TEXTS)
    manifest = store.read_manifest()
    assert manifest.counts.raw == len(TEXTS)
    assert manifest.ingest.rows == len(TEXTS)
    assert manifest.ingest.servers == report.servers
    assert manifest.settings.source.revision == PINNED
    assert (workspace / "out" / CALIBRATION_FILE_NAME).is_file()
    assert messages["context_source"].to_list().count("reply_link") == 4
    assert caplog.records
    assert not [text for text in TEXTS if text in caplog.text]


@pytest.mark.parametrize("stage", [messages_ingest, messages_build])
def test_the_all_zero_revision_stops_the_stage_before_any_download(
    stage: Any, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = params_document()
    document[MESSAGES_SECTION]["source"]["revision"] = "0" * 40
    (workspace / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")

    def refuse(*args: object) -> None:
        raise AssertionError

    monkeypatch.setattr("banhammer.messages.source_fetcher.download_source", refuse)
    with pytest.raises(SettingsError, match="revision not pinned"):
        stage.main()
