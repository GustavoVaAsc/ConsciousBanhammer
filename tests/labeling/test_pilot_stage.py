import json
import logging
import shutil
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME, Verdict
from banhammer.labeling import (
    PILOT_DEV_IDS_FILE_NAME,
    PILOT_EXPORT_FILE_NAME,
    PILOT_REPORT_FILE_NAME,
    PILOT_STRATA_FILE_NAME,
    DevDrawError,
    DevSource,
    DevStratum,
    MinorPairScreen,
    PilotDirectoryError,
    PilotExportStage,
    PilotItemBuilder,
    PilotSampler,
    PilotSettings,
    PilotStore,
    PilotStratum,
    Stage1InputError,
)
from banhammer.messages import EnrichmentSource, MinorSexualGuard
from banhammer.rules import RuleCorpus
from stage1_double import alpha_ruleset, beta_ruleset, messages_frame, pairs_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS = RuleCorpus(rulesets=(alpha_ruleset(), beta_ruleset()))
VERDICTS = ["V0"] * 40 + ["V1"] * 20 + ["V2"] * 12 + ["V3"] * 8
MESSAGE_IDS = [f"m{n:03d}" for n in range(len(VERDICTS))]
TEXTS = {message_id: f"<text {message_id}>" for message_id in MESSAGE_IDS}
PAIR_IDS = [
    f"{'alpha' if n % 2 else 'beta'}|{message_id}" for n, message_id in enumerate(MESSAGE_IDS)
]


def pairs() -> pl.DataFrame:
    rows = []
    for n, pair_id in enumerate(PAIR_IDS):
        parent = f"<parent {n}>" if n % 3 == 0 else None
        rows.extend({"pair_id": pair_id, "fold": fold, "parent_text": parent} for fold in (1, 2))
    return pairs_frame(rows)


def sampling_of(pair_ids: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "pair_id": pair_ids,
            "source": ["random" if n % 2 else "mined" for n in range(len(pair_ids))],
            "inclusion_probability": [0.5 if n % 2 else 0.25 for n in range(len(pair_ids))],
        }
    )


SAMPLING = sampling_of([*PAIR_IDS, "alpha|m000"])


def labels(verdicts: list[str | None] | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {"pair_id": PAIR_IDS, "verdict": verdicts or VERDICTS},
        schema={"pair_id": pl.String, "verdict": pl.String},
    )


def stage_for(
    tmp_path: Path, *, require_dev_draw: bool = False, **overrides: int
) -> PilotExportStage:
    values = {"size": 20, "dev_size": 30, "min_per_class": 3} | overrides
    settings = PilotSettings(
        review_dir=Path("review/messages/pilot"), require_dev_draw=require_dev_draw, **values
    )
    return PilotExportStage(
        PilotSampler(settings, np.random.default_rng(2)),
        PilotStore(tmp_path / "review", tmp_path / "stage1"),
        PilotItemBuilder(CORPUS),
        MinorPairScreen(MinorSexualGuard()),
        require_dev_draw=require_dev_draw,
    )


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_the_export_holds_only_the_pair_the_ruleset_the_parent_and_the_target(
    tmp_path: Path,
) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    items = lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)
    assert len(items) == 20
    for item in items:
        assert set(item) == {"pair_id", "ruleset_id", "rules", "parent", "message", "invocation"}
        rules = item["rules"]
        assert isinstance(rules, list)
        assert {rule["rule_id"] for rule in rules} <= {*CORPUS.rule_ids}
        assert all(
            set(rule)
            == {"rule_id", "text", "scope", "exceptions", "sanction_hint", "discretion_flag"}
            for rule in rules
        )
        assert item["message"] == TEXTS[str(item["pair_id"]).split("|")[1]]


def test_the_export_names_the_whole_ruleset_of_the_pair_in_file_order(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    items = lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)
    alpha = next(item for item in items if item["ruleset_id"] == "alpha")
    assert [rule["rule_id"] for rule in alpha["rules"]] == ["alpha-01", "alpha-02", "alpha-03"]  # type: ignore[attr-defined]
    assert alpha["rules"][0]["text"] == "<alpha rule alpha-01>"  # type: ignore[index]


def test_nothing_the_judge_said_reaches_the_export(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    text = (tmp_path / "review" / PILOT_EXPORT_FILE_NAME).read_text("utf-8")
    for word in (
        "verdict",
        "severity",
        "confidence",
        "stratum",
        "needs_stage2",
        "V0",
        "V1",
        "V2",
        "V3",
    ):
        assert word not in text


def test_the_export_order_does_not_give_the_class_away(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    strata = {
        row["pair_id"]: row["stratum"]
        for row in lines(tmp_path / "review" / PILOT_STRATA_FILE_NAME)
    }
    order = [
        strata[str(item["pair_id"])] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)
    ]
    assert order != sorted(order)


def test_the_hidden_key_and_the_dev_set_hold_ids_and_labels_only(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    strata = lines(tmp_path / "review" / PILOT_STRATA_FILE_NAME)
    dev = lines(tmp_path / "review" / PILOT_DEV_IDS_FILE_NAME)
    assert all(
        set(row) == {"pair_id", "stratum", "source", "inclusion_probability"} for row in strata
    )
    assert all(row["stratum"] in {v.value for v in Verdict} for row in strata)
    assert all(set(row) == {"pair_id"} for row in dev)
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    assert {row["pair_id"] for row in strata} == exported
    assert exported.isdisjoint(row["pair_id"] for row in dev)
    assert len(dev) == 30
    for path in (PILOT_STRATA_FILE_NAME, PILOT_DEV_IDS_FILE_NAME):
        assert "<text" not in (tmp_path / "review" / path).read_text("utf-8")


def test_the_report_counts_each_class_and_flags_the_short_ones(tmp_path: Path) -> None:
    few_bans = [*VERDICTS[:-8], *["V2"] * 6, *["V3"] * 2]
    report = stage_for(tmp_path, min_per_class=5).run(
        labels(few_bans), pairs(), messages_frame(TEXTS), SAMPLING
    )
    by_class = {entry.verdict: entry for entry in report.classes}
    assert by_class[Verdict.V3].available == 2
    assert by_class[Verdict.V3].pilot == 2
    assert by_class[Verdict.V3].pilot_short
    assert not by_class[Verdict.V0].pilot_short
    assert report.pilot == 20
    written = json.loads((tmp_path / "stage1" / PILOT_REPORT_FILE_NAME).read_text("utf-8"))
    assert written["pilot"] == 20
    assert "pair_id" not in json.dumps(written)


def test_pairs_without_a_stage_one_verdict_are_not_drawn(tmp_path: Path) -> None:
    unanswered = [None, *VERDICTS[1:]]
    stage_for(tmp_path).run(labels(unanswered), pairs(), messages_frame(TEXTS), SAMPLING)
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    assert PAIR_IDS[0] not in exported


def test_a_labelled_pair_that_is_not_in_the_pairs_stops_the_run_before_any_write(
    tmp_path: Path,
) -> None:
    extra = pl.concat([labels(), pl.DataFrame({"pair_id": ["alpha|zzz"], "verdict": ["V0"]})])
    with pytest.raises(Stage1InputError, match="1 labelled pair"):
        stage_for(tmp_path).run(extra, pairs(), messages_frame(TEXTS), SAMPLING)
    assert not (tmp_path / "review").exists()


def test_a_message_text_never_reaches_the_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert "<text" not in caplog.text
    assert "<parent" not in caplog.text
    assert "20 pilot" in caplog.text


def test_every_file_the_pilot_writes_and_its_staging_files_are_ignored_by_git() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text("utf-8"))
    review_dir = PilotSettings.model_validate(document["pilot"]).review_dir
    names = (PILOT_EXPORT_FILE_NAME, PILOT_STRATA_FILE_NAME, PILOT_DEV_IDS_FILE_NAME)
    staging = (f".{name}.{'0123456789abcdef' * 2}.tmp" for name in names)
    for name in (*names, *staging):
        ignored = subprocess.run(  # noqa: S603
            [git, "check-ignore", "--no-index", "--quiet", str(review_dir / name)],
            cwd=REPO_ROOT,
            check=False,
        )
        assert ignored.returncode == 0, name


def test_a_label_file_beside_the_pilot_directory_is_not_ignored_by_git() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    kept = subprocess.run(  # noqa: S603
        [git, "check-ignore", "--no-index", "--quiet", "review/messages/pilot_labels.jsonl"],
        cwd=REPO_ROOT,
        check=False,
    )
    assert kept.returncode == 1


def test_the_pilot_directory_is_private_and_so_are_its_files(tmp_path: Path) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    review = tmp_path / "review"
    assert stat.S_IMODE(review.stat().st_mode) == 0o700
    for name in (PILOT_EXPORT_FILE_NAME, PILOT_STRATA_FILE_NAME, PILOT_DEV_IDS_FILE_NAME):
        assert stat.S_IMODE((review / name).stat().st_mode) == 0o600
    assert sorted(path.name for path in review.iterdir()) == sorted(
        (PILOT_EXPORT_FILE_NAME, PILOT_STRATA_FILE_NAME, PILOT_DEV_IDS_FILE_NAME)
    )


def test_a_failed_write_leaves_no_staging_file_in_the_pilot_directory(tmp_path: Path) -> None:
    store = PilotStore(tmp_path / "review", tmp_path / "stage1")

    def broken() -> Iterator[PilotStratum]:
        yield PilotStratum(
            pair_id="alpha|m1",
            stratum=Verdict.V0,
            source=EnrichmentSource.RANDOM,
            inclusion_probability=0.5,
        )
        message = "stop"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="stop"):
        store.write_strata(broken())
    assert list((tmp_path / "review").iterdir()) == []


def test_the_report_counts_the_unanswered_pairs_that_were_left_out(tmp_path: Path) -> None:
    unanswered = [None, None, *VERDICTS[2:]]
    report = stage_for(tmp_path).run(labels(unanswered), pairs(), messages_frame(TEXTS), SAMPLING)
    assert report.unanswered_excluded == 2
    written = json.loads((tmp_path / "stage1" / PILOT_REPORT_FILE_NAME).read_text("utf-8"))
    assert written["unanswered_excluded"] == 2


def test_a_dev_size_of_zero_draws_no_dev_ids(tmp_path: Path) -> None:
    report = stage_for(tmp_path, dev_size=0).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert report.dev == 0
    assert lines(tmp_path / "review" / PILOT_DEV_IDS_FILE_NAME) == []


def test_a_symlinked_pilot_directory_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    messages = tmp_path / "review" / "messages"
    messages.mkdir(parents=True)
    (messages / "pilot").symlink_to(elsewhere, target_is_directory=True)
    store = PilotStore(messages / "pilot", tmp_path / "stage1")
    with pytest.raises(PilotDirectoryError, match="symlink"):
        store.write_export([])
    assert list(elsewhere.iterdir()) == []
    assert not (tmp_path / "stage1").exists()


def test_a_symlinked_parent_of_the_pilot_directory_is_refused(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "review").symlink_to(elsewhere, target_is_directory=True)
    store = PilotStore(tmp_path / "review" / "messages" / "pilot", tmp_path / "stage1")
    with pytest.raises(PilotDirectoryError, match="symlink"):
        store.write_strata([])
    assert list(elsewhere.iterdir()) == []


def test_the_stage_writes_nothing_when_the_pilot_directory_is_a_symlink(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "review").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(PilotDirectoryError):
        stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert list(elsewhere.iterdir()) == []
    assert not (tmp_path / "stage1").exists()


def write_owner_dev(tmp_path: Path, pair_ids: list[str]) -> None:
    PilotStore(tmp_path / "review", tmp_path / "stage1").write_dev_draw(
        DevStratum(pair_id=pair_id, source=DevSource.UNIFORM) for pair_id in pair_ids
    )


def test_the_pairs_of_the_owner_dev_draw_are_in_neither_the_pilot_nor_its_dev_set(
    tmp_path: Path,
) -> None:
    owner = PAIR_IDS[:25]
    write_owner_dev(tmp_path, owner)
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    dev = {row["pair_id"] for row in lines(tmp_path / "review" / PILOT_DEV_IDS_FILE_NAME)}
    assert exported.isdisjoint(owner)
    assert dev.isdisjoint(owner)
    assert report.owner_dev_excluded == 25
    written = json.loads((tmp_path / "stage1" / PILOT_REPORT_FILE_NAME).read_text("utf-8"))
    assert written["owner_dev_excluded"] == 25


def test_without_an_owner_dev_draw_nothing_is_left_out(tmp_path: Path) -> None:
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert report.owner_dev_excluded == 0


def test_an_owner_dev_draw_does_not_count_its_unanswered_pairs_twice(tmp_path: Path) -> None:
    write_owner_dev(tmp_path, PAIR_IDS[:1])
    unanswered = [None, None, *VERDICTS[2:]]
    report = stage_for(tmp_path).run(labels(unanswered), pairs(), messages_frame(TEXTS), SAMPLING)
    assert (report.owner_dev_excluded, report.unanswered_excluded) == (1, 1)


def test_the_pilot_fails_without_a_dev_draw_when_one_is_required(tmp_path: Path) -> None:
    with pytest.raises(DevDrawError, match="labeling_dev_export"):
        stage_for(tmp_path, require_dev_draw=True).run(
            labels(), pairs(), messages_frame(TEXTS), SAMPLING
        )
    assert not (tmp_path / "review").exists()
    assert not (tmp_path / "stage1").exists()


def test_the_pilot_runs_with_a_dev_draw_when_one_is_required(tmp_path: Path) -> None:
    write_owner_dev(tmp_path, PAIR_IDS[:5])
    report = stage_for(tmp_path, require_dev_draw=True).run(
        labels(), pairs(), messages_frame(TEXTS), SAMPLING
    )
    assert report.owner_dev_excluded == 5


def test_an_empty_dev_draw_counts_as_a_draw_that_was_made(tmp_path: Path) -> None:
    write_owner_dev(tmp_path, [])
    report = stage_for(tmp_path, require_dev_draw=True).run(
        labels(), pairs(), messages_frame(TEXTS), SAMPLING
    )
    assert report.owner_dev_excluded == 0


def test_a_pair_that_shares_its_target_message_with_the_owner_dev_draw_is_left_out_too(
    tmp_path: Path,
) -> None:
    sharing = "alpha|m000"
    assert sharing != PAIR_IDS[0]
    twin = (
        pairs()
        .filter(pl.col("pair_id") == PAIR_IDS[0])
        .with_columns(pair_id=pl.lit(sharing), ruleset_id=pl.lit("alpha"))
    )
    more_labels = pl.concat([labels(), pl.DataFrame({"pair_id": [sharing], "verdict": ["V0"]})])
    write_owner_dev(tmp_path, PAIR_IDS[:1])
    report = stage_for(tmp_path).run(
        more_labels, pl.concat([pairs(), twin]), messages_frame(TEXTS), SAMPLING
    )
    assert report.owner_dev_excluded == 2
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    dev = {row["pair_id"] for row in lines(tmp_path / "review" / PILOT_DEV_IDS_FILE_NAME)}
    assert not ({sharing, PAIR_IDS[0]} & (exported | dev))


def test_a_dev_pair_that_is_not_in_the_pairs_stops_the_pilot_before_any_write(
    tmp_path: Path,
) -> None:
    write_owner_dev(tmp_path, [*PAIR_IDS[:3], "alpha|gone"])
    with pytest.raises(Stage1InputError, match="1 pair"):
        stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert not (tmp_path / "stage1").exists()
    assert not (tmp_path / "review" / PILOT_EXPORT_FILE_NAME).exists()


FLAGGED_TEXT = "child porn here"
V3_MESSAGES = MESSAGE_IDS[-8:]


def flagged_inputs(*, by_parent: bool) -> tuple[pl.DataFrame, dict[str, str], set[str]]:
    texts = dict(TEXTS)
    rows = [
        {"pair_id": pair_id, "fold": fold, "parent_text": None}
        for pair_id in PAIR_IDS
        for fold in (1, 2)
    ]
    flagged_messages = set(V3_MESSAGES[:2])
    for message_id in flagged_messages:
        if by_parent:
            for row in rows:
                if row["pair_id"].endswith(message_id):
                    row["parent_text"] = FLAGGED_TEXT
        else:
            texts[message_id] = FLAGGED_TEXT
    flagged_pairs = {pair_id for pair_id in PAIR_IDS if pair_id.split("|")[1] in flagged_messages}
    return pairs_frame(rows), texts, flagged_pairs


@pytest.mark.parametrize("by_parent", [False, True])
def test_a_pair_the_minors_guard_flags_is_left_out_and_counted(
    tmp_path: Path, *, by_parent: bool
) -> None:
    pair_rows, texts, flagged_pairs = flagged_inputs(by_parent=by_parent)
    report = stage_for(tmp_path, size=60, dev_size=0).run(
        labels(), pair_rows, messages_frame(texts), SAMPLING
    )
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    assert not exported & flagged_pairs
    assert report.minor_excluded == len(flagged_pairs)
    path = tmp_path / "stage1" / PILOT_REPORT_FILE_NAME
    assert json.loads(path.read_text("utf-8"))["minor_excluded"] == len(flagged_pairs)
    assert FLAGGED_TEXT not in path.read_text("utf-8")


def test_the_replacement_of_a_flagged_pair_comes_from_its_own_verdict_class(
    tmp_path: Path,
) -> None:
    pair_rows, texts, flagged_pairs = flagged_inputs(by_parent=False)
    report = stage_for(tmp_path, size=24, dev_size=0, min_per_class=6).run(
        labels(), pair_rows, messages_frame(texts), SAMPLING
    )
    by_verdict = {row.verdict: row for row in report.classes}
    assert by_verdict[Verdict.V3].available == 8 - len(flagged_pairs)
    assert by_verdict[Verdict.V3].pilot == 6
    assert not by_verdict[Verdict.V3].pilot_short
    assert by_verdict[Verdict.V0].pilot >= 6


def test_a_run_without_a_flagged_pair_reports_none(tmp_path: Path) -> None:
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert report.minor_excluded == 0


def test_a_pair_is_screened_on_the_invocation_and_the_text_as_they_are_shown(
    tmp_path: Path,
) -> None:
    target = V3_MESSAGES[0]
    shown = messages_frame(TEXTS | {target: "loli"}).with_columns(
        pl.when(pl.col("message_id") == target)
        .then(pl.lit("!nsfw"))
        .otherwise(None)
        .alias("invocation")
    )
    report = stage_for(tmp_path, size=60, dev_size=0).run(labels(), pairs(), shown, SAMPLING)
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    assert not {pair_id for pair_id in exported if pair_id.endswith(target)}
    assert report.minor_excluded == 1


def test_each_exported_item_has_its_source_and_inclusion_probability_in_the_hidden_key_only(
    tmp_path: Path,
) -> None:
    stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    expected = {
        row["pair_id"]: (row["source"], row["inclusion_probability"])
        for row in SAMPLING.iter_rows(named=True)
    }
    strata = lines(tmp_path / "review" / PILOT_STRATA_FILE_NAME)
    assert len(strata) == 20
    assert {row["source"] for row in strata} == {"random", "mined"}
    assert all(
        (row["source"], row["inclusion_probability"]) == expected[str(row["pair_id"])]
        for row in strata
    )
    shown = (tmp_path / "review" / PILOT_EXPORT_FILE_NAME).read_text("utf-8")
    for word in ("source", "inclusion_probability", "mined", "random"):
        assert word not in shown


def test_a_drawn_pair_without_a_sampling_row_stops_the_run_before_any_write(
    tmp_path: Path,
) -> None:
    missing = SAMPLING.filter(pl.col("pair_id") != PAIR_IDS[0])
    with pytest.raises(Stage1InputError, match="have no row in the sampling design"):
        stage_for(tmp_path, size=60, dev_size=0).run(
            labels(), pairs(), messages_frame(TEXTS), missing
        )
    assert not (tmp_path / "review").exists()
    assert not (tmp_path / "stage1").exists()


TRAINING_ONLY = [f"alpha|t{n:03d}" for n in range(20)]


def with_training_only() -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], pl.DataFrame]:
    rows = [
        {"pair_id": pair_id, "fold": fold} for pair_id in TRAINING_ONLY for fold in (1, 2, 3, 4)
    ]
    training = pairs_frame(rows).with_columns(role=pl.lit("train"))
    texts = TEXTS | {pair_id.split("|")[1]: f"<text {pair_id}>" for pair_id in TRAINING_ONLY}
    answered = pl.DataFrame(
        {"pair_id": TRAINING_ONLY, "verdict": ["V3"] * len(TRAINING_ONLY)},
        schema={"pair_id": pl.String, "verdict": pl.String},
    )
    return (
        pl.concat([labels(), answered]),
        pl.concat([pairs(), training]),
        texts,
        sampling_of([*PAIR_IDS, *TRAINING_ONLY]),
    )


def test_a_pair_of_a_training_only_message_is_never_exported_and_is_counted(
    tmp_path: Path,
) -> None:
    every_label, every_pair, texts, design = with_training_only()
    report = stage_for(tmp_path, size=60, dev_size=0, min_per_class=8).run(
        every_label, every_pair, messages_frame(texts), design
    )
    exported = {item["pair_id"] for item in lines(tmp_path / "review" / PILOT_EXPORT_FILE_NAME)}
    held_back = {row["pair_id"] for row in lines(tmp_path / "review" / PILOT_DEV_IDS_FILE_NAME)}
    strata = {row["pair_id"] for row in lines(tmp_path / "review" / PILOT_STRATA_FILE_NAME)}
    assert exported
    assert not (exported | held_back | strata) & set(TRAINING_ONLY)
    assert report.training_only_excluded == len(TRAINING_ONLY)
    by_verdict = {row.verdict: row for row in report.classes}
    assert by_verdict[Verdict.V3].available == 8
    written = json.loads((tmp_path / "stage1" / PILOT_REPORT_FILE_NAME).read_text("utf-8"))
    assert written["training_only_excluded"] == len(TRAINING_ONLY)


def test_a_pool_without_training_only_pairs_reports_none(tmp_path: Path) -> None:
    report = stage_for(tmp_path).run(labels(), pairs(), messages_frame(TEXTS), SAMPLING)
    assert report.training_only_excluded == 0
