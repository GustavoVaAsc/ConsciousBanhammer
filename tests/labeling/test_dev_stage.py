import json
import logging
import re
import shutil
import stat
import subprocess
from collections.abc import Iterable
from pathlib import Path

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    DEV_DRAW_FILE_NAME,
    DEV_IDS_FILE_NAME,
    DEV_ITEMS_FILE_NAME,
    DEV_REPORT_FILE_NAME,
    PAIR_ID_PATTERN,
    PILOT_EXPORT_FILE_NAME,
    DevDrawError,
    DevDrawFile,
    DevExportSettings,
    DevExportStage,
    DevSampler,
    DevStratum,
    MinorPairScreen,
    PilotDirectoryError,
    PilotDirectorySettings,
    PilotItemBuilder,
    PilotStore,
    Stage1InputError,
)
from banhammer.messages import MinorSexualGuard
from banhammer.rules import RuleCorpus
from stage1_double import alpha_ruleset, beta_ruleset, messages_frame, pairs_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS = RuleCorpus(rulesets=(alpha_ruleset(), beta_ruleset()))
HIT_RULES = pl.List(pl.Struct({"rule_id": pl.String, "p_yes": pl.Float64}))
COUNT = 60
MESSAGE_IDS = [f"discord:0123456789abcdef:{n:03x}" for n in range(COUNT)]
PAIR_IDS = [
    f"{'alpha' if n % 2 else 'beta'}|{message_id}" for n, message_id in enumerate(MESSAGE_IDS)
]
TEXTS = {message_id: f"<text {message_id}>" for message_id in MESSAGE_IDS}


def pairs() -> pl.DataFrame:
    return pairs_frame(
        [
            {"pair_id": pair_id, "fold": 1, "parent_text": f"<parent {n}>" if n % 3 == 0 else None}
            for n, pair_id in enumerate(PAIR_IDS)
        ]
    )


def labels(unanswered: int = 0) -> pl.DataFrame:
    rows = [
        {
            "pair_id": pair_id,
            "verdict": None if n < unanswered else ("V1" if n % 4 == 0 else "V0"),
            "hit_rules": None
            if n < unanswered
            else ([{"rule_id": "alpha-01", "p_yes": 0.9}] if n % 4 == 0 else []),
        }
        for n, pair_id in enumerate(PAIR_IDS)
    ]
    return pl.DataFrame(
        rows, schema={"pair_id": pl.String, "verdict": pl.String, "hit_rules": HIT_RULES}
    )


def stage_for(tmp_path: Path, size: int = 10) -> DevExportStage:
    return DevExportStage(
        DevSampler(size, 2),
        PilotStore(tmp_path / "review", tmp_path / "stage1"),
        PilotItemBuilder(CORPUS),
        DevDrawFile(tmp_path / "tracked"),
        MinorPairScreen(MinorSexualGuard()),
    )


def tracked_file(tmp_path: Path) -> Path:
    return tmp_path / "tracked" / DEV_DRAW_FILE_NAME


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def dev_dir(tmp_path: Path) -> Path:
    return tmp_path / "review" / "dev"


def test_the_export_is_what_the_annotator_sees_and_nothing_of_the_judge(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    items = lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)
    assert len(items) == 10
    keys = {"pair_id", "ruleset_id", "rules", "parent", "message", "invocation"}
    assert all(set(item) == keys for item in items)
    assert all(item["message"] == TEXTS[str(item["pair_id"]).split("|")[1]] for item in items)
    text = (dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME).read_text("utf-8")
    assert not [word for word in ("verdict", "p_yes", "hit_rules", "uniform") if word in text]


def test_the_key_and_the_ids_hold_ids_and_the_half_only(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    ids = lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)
    exported = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    assert all(set(row) == {"pair_id", "source"} for row in ids)
    assert {row["source"] for row in ids} == {"uniform", "hit"}
    assert [row["pair_id"] for row in ids] == exported
    for path in (dev_dir(tmp_path) / DEV_IDS_FILE_NAME, tracked_file(tmp_path)):
        assert "<text" not in path.read_text("utf-8")


def test_the_report_holds_counts_only(tmp_path: Path) -> None:
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    written = json.loads((tmp_path / "stage1" / DEV_REPORT_FILE_NAME).read_text("utf-8"))
    assert written["size"] == 10
    assert (written["uniform"], written["hit"]) == (5, 5)
    assert written["labelled_pairs"] == COUNT
    assert report.pairs_with_hit == COUNT // 4
    assert "pair_id" not in json.dumps(written)


def test_a_partial_run_is_enough_and_its_unanswered_pairs_are_left_out(tmp_path: Path) -> None:
    report = stage_for(tmp_path).run(labels(unanswered=30), pairs(), messages_frame(TEXTS))
    exported = {item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)}
    assert exported.isdisjoint(PAIR_IDS[:30])
    assert report.unanswered_excluded == 30


def test_a_labelled_pair_that_is_not_in_the_pairs_stops_the_run_before_any_write(
    tmp_path: Path,
) -> None:
    extra = pl.concat(
        [
            labels(),
            pl.DataFrame(
                {"pair_id": ["alpha|zzz"], "verdict": ["V0"], "hit_rules": [[]]},
                schema={"pair_id": pl.String, "verdict": pl.String, "hit_rules": HIT_RULES},
            ),
        ]
    )
    with pytest.raises(Stage1InputError, match="1 labelled pair"):
        stage_for(tmp_path).run(extra, pairs(), messages_frame(TEXTS))
    assert not (tmp_path / "review").exists()


def test_a_message_text_never_reaches_the_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert "<text" not in caplog.text
    assert "<parent" not in caplog.text
    assert "10 pairs" in caplog.text


def test_the_dev_directory_is_private_and_so_are_its_files(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert stat.S_IMODE((tmp_path / "review").stat().st_mode) == 0o700
    assert stat.S_IMODE(dev_dir(tmp_path).stat().st_mode) == 0o700
    names = sorted(path.name for path in dev_dir(tmp_path).iterdir())
    assert names == sorted((DEV_ITEMS_FILE_NAME, DEV_IDS_FILE_NAME))
    assert all(stat.S_IMODE((dev_dir(tmp_path) / name).stat().st_mode) == 0o600 for name in names)


def test_the_dev_draw_never_touches_the_pilot_files(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert not (tmp_path / "review" / PILOT_EXPORT_FILE_NAME).exists()


def test_a_symlinked_review_directory_is_refused_before_anything_is_written(
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "review").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(PilotDirectoryError, match="symlink"):
        stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert list(elsewhere.iterdir()) == []


def test_a_symlinked_dev_directory_is_refused(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "dev").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(PilotDirectoryError, match="symlink"):
        stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert list(elsewhere.iterdir()) == []


def test_reading_the_dev_ids_of_a_draw_that_was_never_made_gives_none(tmp_path: Path) -> None:
    store = PilotStore(tmp_path / "review", tmp_path / "stage1")
    assert store.read_dev_draw_ids() is None
    assert store.read_dev_draw() is None
    assert not (tmp_path / "review").exists()


def test_the_dev_ids_written_are_the_ones_read_back(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    ids = PilotStore(tmp_path / "review", tmp_path / "stage1").read_dev_draw_ids()
    assert ids == {item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)}


def test_reading_the_dev_ids_through_a_symlink_is_refused(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "review").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(PilotDirectoryError, match="symlink"):
        PilotStore(tmp_path / "review", tmp_path / "stage1").read_dev_draw_ids()


def test_the_dev_files_and_their_staging_files_are_ignored_by_git() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text("utf-8"))
    review_dir = PilotDirectorySettings.model_validate(document["pilot"]).review_dir
    names = (DEV_ITEMS_FILE_NAME, DEV_IDS_FILE_NAME)
    staging = (f".{name}.{'0123456789abcdef' * 2}.tmp" for name in names)
    for name in (*names, *staging):
        ignored = subprocess.run(  # noqa: S603
            [git, "check-ignore", "--no-index", "--quiet", str(review_dir / "dev" / name)],
            cwd=REPO_ROOT,
            check=False,
        )
        assert ignored.returncode == 0, name


def test_the_params_file_holds_the_dev_size() -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text("utf-8"))
    assert DevExportSettings.model_validate(document["dev_export"]).size == 100


def test_a_rerun_keeps_the_pairs_the_owner_has_seen_and_their_order(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(unanswered=20), pairs(), messages_frame(TEXTS))
    first = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    second = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    assert second == first
    assert (report.kept, report.added) == (10, 0)
    ids = [row["pair_id"] for row in lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)]
    assert ids == first


def test_a_larger_size_adds_new_items_after_the_old_ones_and_keeps_their_text(
    tmp_path: Path,
) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    before = lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)
    stage_for(tmp_path, size=16).run(labels(), pairs(), messages_frame(TEXTS))
    after = lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)
    assert after[:10] == before
    assert len({item["pair_id"] for item in after}) == len(after) == 16
    ids = lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)
    assert [row["pair_id"] for row in ids] == [item["pair_id"] for item in after]


def test_a_frozen_pair_that_left_the_pairs_stops_the_run_before_any_write(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    before = (dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME).read_text("utf-8")
    gone = lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)[0]["pair_id"]
    fewer = pairs().filter(pl.col("pair_id") != gone)
    with pytest.raises(Stage1InputError, match="1 pair"):
        stage_for(tmp_path).run(
            labels().filter(pl.col("pair_id") != gone), fewer, messages_frame(TEXTS)
        )
    assert (dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME).read_text("utf-8") == before


def test_a_dev_file_that_is_a_symlink_is_not_read(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    target = tmp_path / "other.jsonl"
    target.write_text('{"pair_id": "alpha|x"}\n', encoding="utf-8")
    ids = dev_dir(tmp_path) / DEV_IDS_FILE_NAME
    ids.unlink()
    ids.symlink_to(target)
    with pytest.raises(PilotDirectoryError, match="symlink"):
        PilotStore(tmp_path / "review", tmp_path / "stage1").read_dev_draw_ids()


def test_the_error_of_a_symlinked_directory_names_the_private_directory_and_its_path(
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "review").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(PilotDirectoryError) as error:
        stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert "private directory" in str(error.value)
    assert str(tmp_path / "review") in str(error.value)


def run(tmp_path: Path, size: int = 10, *, unanswered: int = 0) -> None:
    stage_for(tmp_path, size).run(labels(unanswered), pairs(), messages_frame(TEXTS))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_the_tracked_file_holds_sorted_pair_ids_and_no_half(tmp_path: Path) -> None:
    run(tmp_path)
    tracked = lines(tracked_file(tmp_path))
    private = lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)
    assert all(set(row) == {"pair_id"} for row in tracked)
    assert "source" not in tracked_file(tmp_path).read_text("utf-8")
    ids = [row["pair_id"] for row in tracked]
    assert ids == sorted(ids)
    assert set(ids) == {row["pair_id"] for row in private}
    assert [row["pair_id"] for row in private] != ids
    assert {row["source"] for row in private} == {"uniform", "hit"}


def test_a_lost_private_draw_stops_the_run_with_the_way_to_restore_it(tmp_path: Path) -> None:
    run(tmp_path)
    shutil.rmtree(tmp_path / "review")
    tracked_before = tracked_file(tmp_path).read_text("utf-8")
    with pytest.raises(DevDrawError, match=r"dvc pull.*dvc checkout labeling_dev_export"):
        run(tmp_path)
    assert tracked_file(tmp_path).read_text("utf-8") == tracked_before
    assert not (tmp_path / "review").exists()


def test_a_private_draw_that_covers_fewer_ids_than_the_tracked_file_stops_the_run(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    rows = lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)
    write_rows(dev_dir(tmp_path) / DEV_IDS_FILE_NAME, rows[:4])
    with pytest.raises(DevDrawError, match="dvc pull"):
        run(tmp_path)
    assert lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME) == rows[:4]


def test_a_tracked_file_that_is_behind_the_private_draw_is_rewritten_from_it(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    private = lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)
    items = lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)
    full = tracked_file(tmp_path).read_text("utf-8")
    write_rows(tracked_file(tmp_path), lines(tracked_file(tmp_path))[:4])
    run(tmp_path)
    assert tracked_file(tmp_path).read_text("utf-8") == full
    assert lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME) == private
    assert lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME) == items


def test_a_run_that_stopped_after_the_private_write_of_a_larger_draw_is_healed(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    older = tracked_file(tmp_path).read_text("utf-8")
    run(tmp_path, size=16)
    grown = tracked_file(tmp_path).read_text("utf-8")
    tracked_file(tmp_path).write_text(older, encoding="utf-8")
    run(tmp_path, size=16)
    assert tracked_file(tmp_path).read_text("utf-8") == grown
    assert len(lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)) == 16


def test_the_private_draw_is_written_before_the_tracked_file(tmp_path: Path) -> None:
    order: list[str] = []

    class RecordingStore(PilotStore):
        def write_dev_draw(self, draw: Iterable[DevStratum]) -> Path:
            order.append("private")
            return super().write_dev_draw(draw)

    class RecordingFile(DevDrawFile):
        def write(self, pair_ids: Iterable[str]) -> Path:
            order.append("tracked")
            return super().write(pair_ids)

    DevExportStage(
        DevSampler(10, 2),
        RecordingStore(tmp_path / "review", tmp_path / "stage1"),
        PilotItemBuilder(CORPUS),
        RecordingFile(tmp_path / "tracked"),
        MinorPairScreen(MinorSexualGuard()),
    ).run(labels(), pairs(), messages_frame(TEXTS))
    assert order == ["private", "tracked"]


def test_two_draws_that_each_hold_an_id_the_other_lacks_stop_the_run_with_both_ways_out(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    tracked = lines(tracked_file(tmp_path))
    spare = next(
        pair_id for pair_id in PAIR_IDS if pair_id not in {row["pair_id"] for row in tracked}
    )
    write_rows(tracked_file(tmp_path), [*tracked[:5], {"pair_id": spare}])
    with pytest.raises(DevDrawError, match=r"disagree.*dvc pull.*git checkout"):
        run(tmp_path)


def test_a_missing_tracked_file_with_a_private_draw_keeps_the_draw_and_writes_the_file(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    before = lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)
    tracked_file(tmp_path).unlink()
    run(tmp_path)
    assert lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME) == before
    assert len(lines(tracked_file(tmp_path))) == 10


def test_a_draw_that_grows_keeps_the_old_ids_and_rewrites_the_tracked_file_sorted(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    old = {row["pair_id"] for row in lines(tracked_file(tmp_path))}
    old_items = lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)
    run(tmp_path, size=16)
    ids = [row["pair_id"] for row in lines(tracked_file(tmp_path))]
    assert ids == sorted(ids)
    assert len(ids) == 16
    assert old <= set(ids)
    assert lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)[:10] == old_items


def test_the_draw_is_not_redrawn_while_the_tracked_file_exists_even_if_the_pool_changed(
    tmp_path: Path,
) -> None:
    run(tmp_path, unanswered=20)
    before = lines(tracked_file(tmp_path))
    run(tmp_path)
    assert lines(tracked_file(tmp_path)) == before


def test_a_pair_twice_in_the_tracked_file_stops_the_run_with_the_way_to_restore_it(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    rows = lines(tracked_file(tmp_path))
    write_rows(tracked_file(tmp_path), [*rows, rows[0]])
    with pytest.raises(DevDrawError, match=r"more than once.*git checkout"):
        run(tmp_path)


@pytest.mark.parametrize(
    "line",
    ["not json", '{"pair_id": "alpha|discord:0123456789abcdef:1f", "source": "hit"}', '{"x": 1}'],
)
def test_a_malformed_line_of_the_tracked_file_raises_a_dev_draw_error(
    tmp_path: Path, line: str
) -> None:
    tracked_file(tmp_path).parent.mkdir(parents=True)
    tracked_file(tmp_path).write_text(line + "\n", encoding="utf-8")
    with pytest.raises(DevDrawError, match=r"line 1.*git checkout"):
        DevDrawFile(tmp_path / "tracked").read()


@pytest.mark.parametrize(
    "pair_id",
    ["alpha|m001", "a hit of text", "alpha|discord:0123:1f", "Alpha|discord:0123456789abcdef:1f"],
)
def test_an_id_that_is_not_a_pair_id_is_never_written_to_the_tracked_file(
    tmp_path: Path, pair_id: str
) -> None:
    draw_file = DevDrawFile(tmp_path / "tracked")
    with pytest.raises(DevDrawError, match="form") as error:
        draw_file.write(["alpha|discord:0123456789abcdef:1f", pair_id])
    assert not (tmp_path / "tracked").exists()
    assert pair_id not in str(error.value)


def test_a_symlinked_tracked_file_is_refused_for_reading_and_writing(tmp_path: Path) -> None:
    target = tmp_path / "other.jsonl"
    target.write_text("", encoding="utf-8")
    (tmp_path / "tracked").mkdir()
    tracked_file(tmp_path).symlink_to(target)
    for action in (
        DevDrawFile(tmp_path / "tracked").read,
        lambda: DevDrawFile(tmp_path / "tracked").write([]),
    ):
        with pytest.raises(DevDrawError, match="symlink"):
            action()
    assert target.read_text("utf-8") == ""


def test_a_symlinked_tracked_directory_is_refused_for_reading_and_writing(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "tracked").symlink_to(tmp_path / "real")
    with pytest.raises(DevDrawError, match="symlink"):
        DevDrawFile(tmp_path / "tracked").read()
    with pytest.raises(DevDrawError, match="symlink"):
        DevDrawFile(tmp_path / "tracked").write(["alpha|discord:0123456789abcdef:1f"])
    assert list((tmp_path / "real").iterdir()) == []


def test_the_pair_id_pattern_matches_the_ids_the_pairs_stage_builds() -> None:
    assert re.fullmatch(PAIR_ID_PATTERN, f"alpha|{MESSAGE_IDS[0]}")
    assert re.fullmatch(PAIR_ID_PATTERN, "reddit-askdocs|discord:00ff00ff00ff00ff:123456789")


def test_the_ids_and_the_halves_are_one_file_so_a_stop_cannot_split_them(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    assert sorted(path.name for path in dev_dir(tmp_path).iterdir()) == sorted(
        (DEV_ITEMS_FILE_NAME, DEV_IDS_FILE_NAME)
    )
    assert all("source" in row for row in lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME))


def check_ignore(path: Path) -> int:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    return subprocess.run(  # noqa: S603
        [git, "check-ignore", "--no-index", "--quiet", str(path)], cwd=REPO_ROOT, check=False
    ).returncode


def draw_directory() -> Path:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text("utf-8"))
    return DevExportSettings.model_validate(document["dev_export"]).draw_dir


def test_the_tracked_file_is_not_ignored_by_git() -> None:
    assert check_ignore(draw_directory() / DEV_DRAW_FILE_NAME) == 1


def test_the_staging_file_of_the_tracked_file_is_ignored_by_git() -> None:
    staging = f".{DEV_DRAW_FILE_NAME}.{'0123456789abcdef' * 2}.tmp"
    assert check_ignore(draw_directory() / staging) == 0


@pytest.mark.parametrize(
    "draw_dir",
    [
        "review/messages/pilot",
        "review/messages/pilot/dev",
        "/review/messages",
        "review/rules",
        "review/messages/../x",
    ],
)
def test_the_tracked_directory_is_review_messages_outside_the_ignored_pilot_directory(
    draw_dir: str,
) -> None:
    with pytest.raises(ValueError, match="draw_dir"):
        DevExportSettings.model_validate({"size": 10, "draw_dir": draw_dir})
    assert DevExportSettings.model_validate({"size": 10, "draw_dir": "review/messages"})


FLAGGED_TEXT = "child porn here"


def flagged_texts(message_ids: Iterable[str]) -> dict[str, str]:
    return TEXTS | dict.fromkeys(message_ids, FLAGGED_TEXT)


def test_a_flagged_pair_is_never_newly_drawn_and_is_counted(tmp_path: Path) -> None:
    flagged = MESSAGE_IDS[:20]
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(flagged_texts(flagged)))
    exported = {item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)}
    assert len(exported) == 10
    assert not {pair_id for pair_id in exported if pair_id.split("|")[1] in flagged}
    assert (report.minor_excluded, report.minor_withheld) == (20, 0)
    assert (report.labelled_pairs, report.unanswered_excluded) == (COUNT, 0)
    text = (tmp_path / "stage1" / DEV_REPORT_FILE_NAME).read_text("utf-8")
    assert json.loads(text)["minor_excluded"] == 20
    assert FLAGGED_TEXT not in text


def test_a_flagged_pair_of_the_frozen_draw_keeps_its_record_but_is_not_exported(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    drawn = [row["pair_id"] for row in lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)]
    withheld_id = str(drawn[0])
    texts = flagged_texts([withheld_id.split("|")[1]])
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(texts))
    exported = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    assert withheld_id not in exported
    assert exported == drawn[1:]
    assert [row["pair_id"] for row in lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)] == drawn
    assert withheld_id in {row["pair_id"] for row in lines(tracked_file(tmp_path))}
    assert (report.kept, report.added) == (10, 0)
    assert (report.minor_excluded, report.minor_withheld) == (0, 1)


def test_a_pair_is_screened_on_the_invocation_and_the_text_as_they_are_shown(
    tmp_path: Path,
) -> None:
    target = MESSAGE_IDS[0]
    shown = messages_frame(TEXTS | {target: "loli"}).with_columns(
        pl.when(pl.col("message_id") == target)
        .then(pl.lit("!nsfw"))
        .otherwise(None)
        .alias("invocation")
    )
    report = stage_for(tmp_path, size=10).run(labels(), pairs(), shown)
    exported = {item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)}
    assert not {pair_id for pair_id in exported if pair_id.endswith(target)}
    assert (report.minor_excluded, report.minor_withheld) == (1, 0)


NEW_IDS = [f"discord:fedcba9876543210:{n:03x}" for n in range(40)]
NEW_PAIR_IDS = [
    f"{'alpha' if n % 2 else 'beta'}|{message_id}" for n, message_id in enumerate(NEW_IDS)
]
TRAINING_ONLY_IDS = [f"external:clandestino-ai:{n:03d}" for n in range(30)]
TRAINING_ONLY_PAIR_IDS = [f"alpha|{message_id}" for message_id in TRAINING_ONLY_IDS]


def enriched_inputs() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    new_rows = [{"pair_id": pair_id, "fold": 1} for pair_id in NEW_PAIR_IDS]
    training_rows = [
        {"pair_id": pair_id, "fold": fold} for pair_id in TRAINING_ONLY_PAIR_IDS for fold in (1, 2)
    ]
    training = pairs_frame(training_rows).with_columns(role=pl.lit("train"))
    texts = TEXTS | {message_id: f"<text {message_id}>" for message_id in NEW_IDS}
    texts |= {message_id: f"<text {message_id}>" for message_id in TRAINING_ONLY_IDS}
    hit = [{"rule_id": "alpha-01", "p_yes": 1.0}]
    new_labels = pl.DataFrame(
        [
            {"pair_id": pair_id, "verdict": "V1", "hit_rules": hit}
            for pair_id in [*NEW_PAIR_IDS, *TRAINING_ONLY_PAIR_IDS]
        ],
        schema={"pair_id": pl.String, "verdict": pl.String, "hit_rules": HIT_RULES},
    )
    return (
        pl.concat([labels(), new_labels]),
        pl.concat([pairs(), pairs_frame(new_rows), training]),
        messages_frame(texts),
    )


def test_a_draw_made_on_the_frozen_pairs_is_kept_when_the_pool_is_enriched(
    tmp_path: Path,
) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    frozen = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    tracked = lines(tracked_file(tmp_path))
    enriched_labels, enriched_pairs, enriched_messages = enriched_inputs()
    report = stage_for(tmp_path).run(enriched_labels, enriched_pairs, enriched_messages)
    assert [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)] == frozen
    assert [row["pair_id"] for row in lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)] == frozen
    assert lines(tracked_file(tmp_path)) == tracked
    assert (report.kept, report.added) == (10, 0)


def test_a_larger_size_on_the_enriched_pool_adds_only_the_shortfall_after_the_frozen_pairs(
    tmp_path: Path,
) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS))
    frozen = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    enriched_labels, enriched_pairs, enriched_messages = enriched_inputs()
    report = stage_for(tmp_path, size=16).run(enriched_labels, enriched_pairs, enriched_messages)
    after = [item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)]
    assert after[:10] == frozen
    assert (report.kept, report.added) == (10, 6)
    assert not set(after[10:]) & set(TRAINING_ONLY_PAIR_IDS)


def test_a_pair_of_a_training_only_message_is_never_drawn_and_is_counted(tmp_path: Path) -> None:
    enriched_labels, enriched_pairs, enriched_messages = enriched_inputs()
    report = stage_for(tmp_path, size=60).run(enriched_labels, enriched_pairs, enriched_messages)
    drawn = {row["pair_id"] for row in lines(dev_dir(tmp_path) / DEV_IDS_FILE_NAME)}
    exported = {item["pair_id"] for item in lines(dev_dir(tmp_path) / DEV_ITEMS_FILE_NAME)}
    assert not (drawn | exported) & set(TRAINING_ONLY_PAIR_IDS)
    assert report.training_only_excluded == len(TRAINING_ONLY_PAIR_IDS)
    assert report.labelled_pairs == COUNT + len(NEW_PAIR_IDS)
    written = json.loads((tmp_path / "stage1" / DEV_REPORT_FILE_NAME).read_text("utf-8"))
    assert written["training_only_excluded"] == len(TRAINING_ONLY_PAIR_IDS)
