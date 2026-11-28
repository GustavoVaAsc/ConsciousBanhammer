import threading

import pytest
from huggingface_hub import RepoFile, RepoFolder
from huggingface_hub.errors import HFValidationError

from banhammer.messages import (
    SelectionSettings,
    SourceDownloadError,
    SourceSettings,
    list_file_sizes,
)

REVISION = "cd" * 20


def source() -> SourceSettings:
    selection = SelectionSettings(
        locales=("es-ES",), bytes_per_language=10, max_servers_per_language=1, max_file_bytes=10
    )
    return SourceSettings(
        repo_id="org/data",
        revision=REVISION,
        license="cc-by-4.0",
        etag_timeout=7.5,
        listing_timeout=0.2,
        download_timeout=60,
        selection=selection,
    )


def file(path: str, size: int) -> RepoFile:
    return RepoFile(path=path, size=size, oid="a" * 40)


def test_the_sizes_of_the_files_at_the_pinned_commit_are_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    class FakeApi:
        def list_repo_tree(self, repo_id: str, **kwargs: object) -> list[RepoFile | RepoFolder]:
            seen.update(kwargs, repo_id=repo_id)
            return [
                file("1.json", 10),
                file("servers.json", 20),
                RepoFolder(path="dir", oid="b" * 40),
            ]

    monkeypatch.setattr("banhammer.messages.source_listing.HfApi", FakeApi)
    assert list_file_sizes(source()) == {"1.json": 10, "servers.json": 20}
    assert seen == {"repo_id": "org/data", "repo_type": "dataset", "revision": REVISION}


@pytest.mark.parametrize("error", [OSError("hub text /secret/path"), HFValidationError("bad id")])
def test_a_hub_failure_names_the_class_repo_and_revision_but_not_the_hub_text(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    class FailingApi:
        def list_repo_tree(self, repo_id: str, **kwargs: object) -> list[RepoFile]:
            raise error

    monkeypatch.setattr("banhammer.messages.source_listing.HfApi", FailingApi)
    with pytest.raises(SourceDownloadError, match=REVISION) as raised:
        list_file_sizes(source())
    assert type(error).__name__ in str(raised.value)
    assert "org/data" in str(raised.value)
    assert str(error) not in str(raised.value)


def test_a_listing_that_stalls_fails_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    class StalledApi:
        def list_repo_tree(self, repo_id: str, **kwargs: object) -> list[RepoFile]:
            release.wait()
            return []

    monkeypatch.setattr("banhammer.messages.source_listing.HfApi", StalledApi)
    try:
        with pytest.raises(SourceDownloadError, match=r"the file listing did not finish"):
            list_file_sizes(source())
    finally:
        release.set()
