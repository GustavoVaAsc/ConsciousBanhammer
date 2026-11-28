import json
from pathlib import Path

import pytest
from huggingface_hub import constants as hub_constants

from banhammer.core.seeding import Seeder
from banhammer.messages import (
    SelectedServer,
    SelectionSettings,
    ServerSelector,
    SourceDownloadError,
    SourceFetcher,
    SourceSettings,
)

REVISION = "cd" * 20
MB = 1_000_000
INDEX = [
    {"id": "100", "preferred_locale": "es-ES", "name": "Uno", "description": "dropped"},
    {"id": "200", "preferred_locale": "en-US", "name": "Dos"},
    {"id": "300", "preferred_locale": "fr", "name": "Tres"},
    {"id": "400", "preferred_locale": "en-US", "name": "Cuatro"},
]
SIZES = {
    "servers.json": 9 * MB,
    "100.json": 5 * MB,
    "200.json": 6 * MB,
    "300.json": 7 * MB,
    "400.json": 2_000 * MB,
    "empty_400.json": 2,
    "README.md": 1,
}


def source() -> SourceSettings:
    selection = SelectionSettings(
        locales=("es-ES", "en-US"),
        bytes_per_language=50 * MB,
        max_servers_per_language=5,
        max_file_bytes=50 * MB,
    )
    return SourceSettings(
        repo_id="org/data",
        revision=REVISION,
        license="cc-by-4.0",
        etag_timeout=7.5,
        listing_timeout=11,
        download_timeout=22,
        selection=selection,
    )


class FakeHub:
    def __init__(self, directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.directory = directory
        self.patterns: list[list[str]] = []
        self.deadlines: list[float] = []
        self.sizes_by_name = dict(SIZES)
        self.listed = 0
        monkeypatch.setattr("banhammer.messages.source_fetcher.download_source", self.download)
        monkeypatch.setattr("banhammer.messages.source_fetcher.list_file_sizes", self.sizes)
        monkeypatch.setattr("banhammer.messages.source_fetcher.monotonic", lambda: 0.0)

    def download(
        self, settings: SourceSettings, target: Path, patterns: list[str], deadline: float
    ) -> list[Path]:
        assert settings == source()
        assert target == self.directory
        self.patterns.append(list(patterns))
        self.deadlines.append(deadline)
        paths = [self.directory / name for name in patterns]
        for path in paths:
            path.write_text(json.dumps(INDEX) if path.name == "servers.json" else "", "utf-8")
        return paths

    def sizes(self, settings: SourceSettings) -> dict[str, int]:
        assert settings == source()
        self.listed += 1
        return self.sizes_by_name


def fetcher(directory: Path) -> SourceFetcher:
    selector = ServerSelector(source().selection, Seeder(1))
    return SourceFetcher(source(), directory, selector)


def test_the_index_is_fetched_first_and_then_only_the_chosen_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(tmp_path, monkeypatch)
    fetched = fetcher(tmp_path).fetch()
    assert hub.patterns == [["servers.json"], ["100.json", "200.json"]]
    assert fetched.files == (tmp_path / "100.json", tmp_path / "200.json")
    assert fetched.servers == (
        SelectedServer(file_name="100.json", locale="es-ES", size_bytes=5 * MB),
        SelectedServer(file_name="200.json", locale="en-US", size_bytes=6 * MB),
    )
    assert hub.listed == 1
    assert hub.deadlines == [22, 22]


@pytest.mark.parametrize("size", [None, 64 * 1024 * 1024 + 1])
def test_a_missing_or_oversize_server_index_is_refused_before_it_is_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int | None
) -> None:
    hub = FakeHub(tmp_path, monkeypatch)
    if size is None:
        del hub.sizes_by_name["servers.json"]
    else:
        hub.sizes_by_name["servers.json"] = size
    with pytest.raises(SourceDownloadError, match="server index is missing or larger"):
        fetcher(tmp_path).fetch()
    assert hub.patterns == []


def test_one_deadline_covers_the_index_and_the_chosen_files_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    calls: list[str] = []

    def hub_download(**kwargs: object) -> str:
        name = str(kwargs["filename"])
        calls.append(name)
        clock[0] += 10
        path = Path(str(kwargs["local_dir"])) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(INDEX) if name == "servers.json" else "", "utf-8")
        return str(path)

    def now() -> float:
        return clock[0]

    monkeypatch.setattr(hub_constants, "HF_HUB_DISABLE_XET", True)
    monkeypatch.setattr("banhammer.messages.source_fetcher.list_file_sizes", lambda _: SIZES)
    monkeypatch.setattr("banhammer.messages.source_fetcher.monotonic", now)
    monkeypatch.setattr("banhammer.messages.source_download.monotonic", now)
    monkeypatch.setattr("banhammer.messages.source_download.hf_hub_download", hub_download)
    settings = source().model_copy(update={"download_timeout": 15})
    selector = ServerSelector(settings.selection, Seeder(1))
    with pytest.raises(SourceDownloadError, match=r"1 of 2 file\(s\) done"):
        SourceFetcher(settings, tmp_path, selector).fetch()
    assert calls == ["servers.json", "100.json"]
