import math
import os
import threading
from pathlib import Path

import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils._runtime import is_xet_available

from banhammer.messages import SourceDownloadError, SourceSettings, disable_xet, download_source
from banhammer.messages.settings import SelectionSettings

REVISION = "cd" * 20
NAMES = ["100.json", "200.json", "300.json"]
DEADLINE = math.inf
CLOCK_DEADLINE = 100.0


@pytest.fixture(autouse=True)
def plain_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub_constants, "HF_HUB_DISABLE_XET", True)


def source() -> SourceSettings:
    selection = SelectionSettings(
        locales=("es-ES",),
        bytes_per_language=10,
        max_servers_per_language=1,
        max_file_bytes=10,
    )
    return SourceSettings(
        repo_id="org/data",
        revision=REVISION,
        license="cc-by-4.0",
        etag_timeout=7.5,
        listing_timeout=30,
        download_timeout=60,
        selection=selection,
    )


class FakeHub:
    """A hub that writes each requested file into `local_dir` and records the calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, object]] = []
        self.threads: list[threading.Thread] = []
        monkeypatch.setattr("banhammer.messages.source_download.hf_hub_download", self.download)

    def download(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        self.threads.append(threading.current_thread())
        path = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return str(path)


class FakeClock:
    """A monotonic clock that jumps by `step` seconds each time it is read."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, step: float) -> None:
        self._now = 0.0
        self._step = step
        monkeypatch.setattr("banhammer.messages.source_download.monotonic", self.read)

    def read(self) -> float:
        now = self._now
        self._now += self._step
        return now


def test_every_file_is_requested_at_the_pinned_commit_into_the_revision_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(monkeypatch)
    files = download_source(source(), tmp_path, NAMES, DEADLINE)
    assert files == [tmp_path / REVISION / name for name in NAMES]
    assert [call["filename"] for call in hub.calls] == NAMES
    for call in hub.calls:
        assert call == {
            "repo_id": "org/data",
            "repo_type": "dataset",
            "revision": REVISION,
            "filename": call["filename"],
            "local_dir": tmp_path / REVISION,
            "etag_timeout": 7.5,
        }


def test_the_files_are_fetched_in_the_calling_thread_so_no_worker_outlives_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(monkeypatch)
    download_source(source(), tmp_path, NAMES, DEADLINE)
    assert set(hub.threads) == {threading.current_thread()}


def test_the_deadline_is_checked_before_each_file_and_stops_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(monkeypatch)
    FakeClock(monkeypatch, step=60)
    with pytest.raises(
        SourceDownloadError, match=r"passed its deadline: 2 of 3 file\(s\) done"
    ) as raised:
        download_source(source(), tmp_path, NAMES, CLOCK_DEADLINE)
    assert [call["filename"] for call in hub.calls] == NAMES[:2]
    assert "100.json" not in str(raised.value)


def test_a_download_within_the_deadline_is_not_cut_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(monkeypatch)
    FakeClock(monkeypatch, step=10)
    assert len(download_source(source(), tmp_path, NAMES, CLOCK_DEADLINE)) == 3
    assert len(hub.calls) == 3


@pytest.mark.parametrize(
    "name",
    ["", "a/b.json", "../x.json", "/etc/passwd", "*.json", "a b.json", ".hidden", "x\n.json"],
)
def test_a_name_that_is_not_a_plain_file_name_never_reaches_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    hub = FakeHub(monkeypatch)
    with pytest.raises(SourceDownloadError, match=r"1 invalid file name\(s\) among 2") as raised:
        download_source(source(), tmp_path, ["100.json", name], DEADLINE)
    assert hub.calls == []
    assert name not in str(raised.value) or name == ""


def test_no_name_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(monkeypatch)
    with pytest.raises(SourceDownloadError, match="among 0 requested"):
        download_source(source(), tmp_path, [], DEADLINE)
    assert hub.calls == []


def test_files_of_an_earlier_selection_are_left_alone_and_not_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeHub(monkeypatch)
    stale = tmp_path / REVISION / "old.pkl"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"")
    files = download_source(source(), tmp_path, ["100.json"], DEADLINE)
    assert [path.name for path in files] == ["100.json"]
    assert stale.is_file()


@pytest.mark.parametrize("error", [OSError("hub text /secret/path"), HFValidationError("bad id")])
def test_hub_failures_name_the_class_repo_and_revision_but_not_the_hub_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def failing(**_: object) -> str:
        raise error

    monkeypatch.setattr("banhammer.messages.source_download.hf_hub_download", failing)
    with pytest.raises(SourceDownloadError, match=REVISION) as raised:
        download_source(source(), tmp_path, NAMES, DEADLINE)
    assert type(error).__name__ in str(raised.value)
    assert "org/data" in str(raised.value)
    assert str(error) not in str(raised.value)


@pytest.mark.parametrize("returned", ["elsewhere/100.json", None])
def test_a_path_other_than_the_expected_one_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returned: str | None
) -> None:
    def misplaced(**_: object) -> str | None:
        return None if returned is None else str(tmp_path / returned)

    monkeypatch.setattr("banhammer.messages.source_download.hf_hub_download", misplaced)
    with pytest.raises(SourceDownloadError, match="unexpected path"):
        download_source(source(), tmp_path, ["100.json"], DEADLINE)


def test_symlinks_in_the_revision_directory_are_rejected_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(monkeypatch)
    directory = tmp_path / REVISION
    directory.mkdir()
    (directory / "dangling.json").symlink_to(tmp_path / "missing.json")
    with pytest.raises(SourceDownloadError, match=r"1 symlink\(s\) are not allowed") as raised:
        download_source(source(), tmp_path, NAMES, DEADLINE)
    assert hub.calls == []
    assert "dangling" not in str(raised.value)


def test_a_symlink_written_by_the_hub_step_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"")

    def linking(**kwargs: object) -> str:
        root = Path(str(kwargs["local_dir"]))
        root.mkdir(parents=True, exist_ok=True)
        (root / "100.json").symlink_to(outside)
        return str(root / "100.json")

    monkeypatch.setattr("banhammer.messages.source_download.hf_hub_download", linking)
    with pytest.raises(SourceDownloadError, match=r"symlink\(s\) are not allowed"):
        download_source(source(), tmp_path / "raw", ["100.json"], DEADLINE)


def test_a_symlinked_revision_directory_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / REVISION).symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(SourceDownloadError, match=r"symlink\(s\) are not allowed"):
        download_source(source(), tmp_path, NAMES, DEADLINE)


def test_the_download_refuses_to_run_while_xet_is_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub(monkeypatch)
    monkeypatch.setattr(hub_constants, "HF_HUB_DISABLE_XET", False)
    with pytest.raises(SourceDownloadError, match="call disable_xet"):
        download_source(source(), tmp_path, NAMES, DEADLINE)
    assert hub.calls == []


def test_disable_xet_switches_the_library_to_plain_http_after_it_was_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("hf_xet")
    monkeypatch.setattr(hub_constants, "HF_HUB_DISABLE_XET", False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    assert is_xet_available()
    disable_xet()
    assert not is_xet_available()
    assert hub_constants.HF_HUB_DISABLE_XET is True
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
