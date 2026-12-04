import hashlib
from pathlib import Path

import httpx2
import polars as pl
import pytest

from banhammer.core.constants import Language
from banhammer.core.seeding import Seeder
from banhammer.messages import (
    DownloadLimits,
    ExternalColumns,
    ExternalDownloader,
    ExternalDrawSettings,
    ExternalFile,
    ExternalSet,
    ExternalSetError,
    ExternalSetSettings,
    ExternalSettings,
    ExternalStage,
    ExternalStore,
    TextScreen,
)

BODY = b"id,text,toxic\n1,hola,1\n2,adios,0\n"
SHA = hashlib.sha256(BODY).hexdigest()
LIMITS = DownloadLimits(timeout=5, deadline=100)


def file_for(name: str = "s.csv", sha: str = SHA, max_bytes: int = 1000) -> ExternalFile:
    return ExternalFile(
        url=f"https://example.org/{name}", sha256=sha, max_bytes=max_bytes, name=name
    )


def downloader(tmp_path: Path, handler: object, clock: object | None = None) -> ExternalDownloader:
    transport = httpx2.MockTransport(handler)  # type: ignore[arg-type]
    if clock is None:
        return ExternalDownloader(tmp_path, LIMITS, transport)
    return ExternalDownloader(tmp_path, LIMITS, transport, clock)  # type: ignore[arg-type]


def serve(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, content=BODY)


def test_a_file_is_fetched_checked_and_not_fetched_again(tmp_path: Path) -> None:
    calls: list[str] = []

    def counting(request: httpx2.Request) -> httpx2.Response:
        calls.append(str(request.url))
        return serve(request)

    client = downloader(tmp_path, counting)
    paths = client.fetch(ExternalSet.CLANDESTINO, [file_for()])
    assert paths == (tmp_path / "clandestino" / "s.csv",)
    assert paths[0].read_bytes() == BODY
    client.fetch(ExternalSet.CLANDESTINO, [file_for()])
    assert len(calls) == 1


def test_a_file_that_differs_from_its_pin_is_refused_and_leaves_nothing(tmp_path: Path) -> None:
    client = downloader(tmp_path, serve)
    with pytest.raises(ExternalSetError, match="pins"):
        client.fetch(ExternalSet.CLANDESTINO, [file_for(sha="b" * 64)])
    assert list((tmp_path / "clandestino").iterdir()) == []


def test_a_download_over_its_size_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ExternalSetError, match="bytes"):
        downloader(tmp_path, serve).fetch(ExternalSet.CLANDESTINO, [file_for(max_bytes=5)])


def test_an_http_error_is_reported_without_the_response(tmp_path: Path) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404, content=b"secret")

    with pytest.raises(ExternalSetError, match="failed") as error:
        downloader(tmp_path, refuse).fetch(ExternalSet.CLANDESTINO, [file_for()])
    assert "secret" not in str(error.value)


def test_a_download_that_outlasts_its_deadline_is_stopped(tmp_path: Path) -> None:
    ticks = iter(range(0, 10000, 200))

    def clock() -> float:
        return float(next(ticks))

    with pytest.raises(ExternalSetError, match="seconds"):
        downloader(tmp_path, serve, clock).fetch(ExternalSet.CLANDESTINO, [file_for()])


def test_a_redirect_to_a_url_that_is_not_https_is_refused(tmp_path: Path) -> None:
    def redirect(request: httpx2.Request) -> httpx2.Response:
        if request.url.scheme == "https":
            return httpx2.Response(302, headers={"location": "http://example.org/plain"})
        return httpx2.Response(200, content=BODY)

    with pytest.raises(ExternalSetError, match="https"):
        downloader(tmp_path, redirect).fetch(ExternalSet.CLANDESTINO, [file_for()])


def set_settings(quota: int, name: str = "s.csv") -> ExternalSetSettings:
    return ExternalSetSettings(
        language=Language.ES,
        license="MIT",
        license_note=None,
        files=(file_for(name),),
        columns=ExternalColumns(
            text="text",
            source_id="id",
            label="toxic",
            annotator_majority=None,
            thread=None,
            ai_generated=None,
        ),
        ai_values=(),
        drop_unlabelled=False,
        pseudo_thread_rows=2,
        draw=ExternalDrawSettings(toxic_from=0.5, toxic_quota=quota, other_quota=quota),
    )


class LocalFiles:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def fetch(self, name: ExternalSet, files: object) -> tuple[Path, ...]:
        rows = ["id,text,toxic"]
        rows += [f"{index},{name.value} message {index},{index % 2}" for index in range(40)]
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{name.value}.csv"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return (path,)


def external_settings(tmp_path: Path, quotas: dict[str, int]) -> ExternalSettings:
    sets = {name: set_settings(quotas.get(name, 3)) for name in ExternalSet}
    return ExternalSettings(
        raw_dir=tmp_path / "raw",
        output_dir=tmp_path / "out",
        download=LIMITS,
        civil_comments=sets[ExternalSet.CIVIL_COMMENTS],
        clandestino=sets[ExternalSet.CLANDESTINO],
        toxicity_protests_es=sets[ExternalSet.TOXICITY_PROTESTS_ES],
        haternet=sets[ExternalSet.HATERNET],
    )


def run_stage(tmp_path: Path, quotas: dict[str, int]) -> tuple[pl.DataFrame, dict[str, int]]:
    settings = external_settings(tmp_path, quotas)
    store = ExternalStore(settings.output_dir)
    manifest = ExternalStage(settings, LocalFiles(tmp_path), store, Seeder(7), TextScreen(0)).run()  # type: ignore[arg-type]
    return store.read_messages(), {entry.name: sum(entry.drawn.values()) for entry in manifest.sets}


def test_the_stage_draws_each_set_and_records_the_provenance(tmp_path: Path) -> None:
    messages, drawn = run_stage(tmp_path, {})
    assert drawn == dict.fromkeys((name.value for name in ExternalSet), 6)
    assert messages.height == 24
    assert set(messages["source"]) == {name.value for name in ExternalSet}
    assert messages["channel_id"].n_unique() > 4
    assert all("external message" not in channel for channel in messages["channel_id"])


def test_changing_the_quota_of_one_set_does_not_move_the_draw_of_another(tmp_path: Path) -> None:
    first, _ = run_stage(tmp_path / "a", {})
    second, _ = run_stage(tmp_path / "b", {"haternet": 5})
    keep = "civil_comments"
    left = first.filter(pl.col("source") == keep).sort("message_id")["message_id"]
    right = second.filter(pl.col("source") == keep).sort("message_id")["message_id"]
    assert left.to_list() == right.to_list()


def test_a_redirect_through_a_plain_http_hop_is_refused_even_if_it_ends_on_https(
    tmp_path: Path,
) -> None:
    hops: list[str] = []

    def bounce(request: httpx2.Request) -> httpx2.Response:
        hops.append(request.url.scheme)
        if request.url.path == "/s.csv":
            return httpx2.Response(302, headers={"location": "http://example.org/hop"})
        if request.url.path == "/hop":
            return httpx2.Response(302, headers={"location": "https://example.org/final"})
        return httpx2.Response(200, content=BODY)

    with pytest.raises(ExternalSetError, match="https"):
        downloader(tmp_path, bounce).fetch(ExternalSet.CLANDESTINO, [file_for()])
    assert hops == ["https"]


def test_the_deadline_is_shared_by_all_the_files_of_a_set(tmp_path: Path) -> None:
    ticks = iter([0.0, 10.0, 20.0, 101.0])

    def clock() -> float:
        return next(ticks)

    files = [file_for("a.csv"), file_for("b.csv")]
    with pytest.raises(ExternalSetError, match="within 100"):
        downloader(tmp_path, serve, clock).fetch(ExternalSet.CLANDESTINO, files)


def test_the_timeout_of_a_request_is_cut_to_the_time_left(tmp_path: Path) -> None:
    seen: list[object] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(200, content=BODY)

    ticks = iter([0.0, 98.0, 98.5, 99.0, 99.0, 99.0])
    downloader(tmp_path, record, lambda: next(ticks)).fetch(ExternalSet.CLANDESTINO, [file_for()])
    assert seen[0]["read"] == pytest.approx(2.0)  # type: ignore[index]


class DuplicatedKeyFiles(LocalFiles):
    def fetch(self, name: ExternalSet, files: object) -> tuple[Path, ...]:
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{name.value}.csv"
        path.write_text("id,text,toxic\n1,secret one,1\n1,secret two,0\n2,other,0\n", "utf-8")
        return (path,)


def test_a_repeated_source_key_stops_the_set_before_the_draw_with_a_count_only_error(
    tmp_path: Path,
) -> None:
    settings = external_settings(tmp_path, {})
    stage = ExternalStage(
        settings,
        DuplicatedKeyFiles(tmp_path),  # type: ignore[arg-type]
        ExternalStore(settings.output_dir),
        Seeder(7),
        TextScreen(0),
    )
    with pytest.raises(ExternalSetError, match=r"2 row\(s\) share a source key") as error:
        stage.run()
    assert "secret" not in str(error.value)
    assert not (settings.output_dir / "external_messages.parquet").exists()
