from pathlib import Path
from typing import Any

import polars as pl
import pytest

from banhammer.labeling import STAGE1_LABELS_FILE_NAME, Stage1Store
from banhammer.messages import MessageSchemaError

COLUMNS = {
    "pair_id": pl.String,
    "rule_ids": pl.List(pl.String),
    "verdict": pl.String,
    "severity": pl.Int64,
    "confidence": pl.Float64,
    "confidence_source": pl.String,
    "discretion_used": pl.Boolean,
    "max_p_yes": pl.Float64,
    "hit_rules": pl.List(pl.Struct({"rule_id": pl.String, "p_yes": pl.Float64})),
    "answer_source": pl.String,
    "prompt_version": pl.String,
    "prompt_hash": pl.String,
    "model": pl.String,
    "revision": pl.String,
    "shuffle_seed": pl.Int64,
    "needs_stage2": pl.Boolean,
}


def row(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "pair_id": "alpha|m1",
        "rule_ids": ["alpha-01"],
        "verdict": "V1",
        "severity": 1,
        "confidence": 0.9,
        "confidence_source": "verdict",
        "discretion_used": False,
        "max_p_yes": 0.9,
        "hit_rules": [{"rule_id": "alpha-01", "p_yes": 0.9}],
        "answer_source": "judge",
        "prompt_version": "verdict-v2+0123456789ab",
        "prompt_hash": "0123456789ab",
        "model": "m",
        "revision": "r",
        "shuffle_seed": 5,
        "needs_stage2": False,
    }
    return fields | overrides


def frame(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=COLUMNS)


def unanswered(**overrides: Any) -> dict[str, Any]:
    nulls = {
        "rule_ids": None,
        "verdict": None,
        "severity": None,
        "confidence": None,
        "confidence_source": None,
        "discretion_used": None,
        "max_p_yes": None,
        "hit_rules": None,
        "answer_source": "exhausted",
        "needs_stage2": True,
    }
    return row(**(nulls | overrides))


def test_valid_labels_round_trip_through_the_store(tmp_path: Path) -> None:
    store = Stage1Store(tmp_path)
    labels = frame(
        row(),
        row(pair_id="alpha|m2", rule_ids=[], verdict="V0", severity=0),
        row(
            pair_id="alpha|m4",
            rule_ids=[],
            verdict="V0",
            severity=0,
            hit_rules=[],
            max_p_yes=0.2,
            confidence_source="no_hit",
        ),
        unanswered(pair_id="alpha|m3"),
    )
    store.write_labels(labels)
    assert (tmp_path / STAGE1_LABELS_FILE_NAME).is_file()
    assert store.read_labels().equals(labels)


@pytest.mark.parametrize(
    "bad",
    [
        row(verdict="V0", severity=1, rule_ids=[]),
        row(verdict="V1", severity=3),
        row(verdict="V0", severity=0),
        row(rule_ids=[]),
        row(verdict="V9"),
        row(confidence=1.2),
        row(answer_source="rule"),
        row(pair_id=""),
        unanswered(needs_stage2=False),
        unanswered(answer_source="judge"),
        row(answer_source="rejected"),
        row(shuffle_seed=-1),
        row(max_p_yes=1.2),
        row(max_p_yes=-0.1),
        row(max_p_yes=None),
        row(hit_rules=None),
        row(hit_rules=[{"rule_id": "alpha-01", "p_yes": 0.95}]),
        row(rule_ids=["alpha-02"]),
        row(hit_rules=[]),
    ],
)
def test_labels_that_break_the_schema_are_never_written(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    with pytest.raises(MessageSchemaError):
        Stage1Store(tmp_path).write_labels(frame(bad))
    assert not (tmp_path / STAGE1_LABELS_FILE_NAME).exists()


def test_a_pair_labelled_twice_or_an_extra_column_is_refused(tmp_path: Path) -> None:
    with pytest.raises(MessageSchemaError):
        Stage1Store(tmp_path).write_labels(frame(row(), row()))
    with pytest.raises(MessageSchemaError):
        Stage1Store(tmp_path).write_labels(frame(row()).with_columns(extra=pl.lit(1)))


def test_the_error_names_checks_and_counts_never_values(tmp_path: Path) -> None:
    with pytest.raises(MessageSchemaError) as error:
        Stage1Store(tmp_path).write_labels(frame(row(pair_id="secret-pair|id", severity=3)))
    assert "secret-pair" not in str(error.value)


@pytest.mark.parametrize(
    "bad",
    [
        row(confidence_source="self_reported"),
        row(confidence_source=None),
        row(confidence_source="no_hit"),
        row(rule_ids=[], verdict="V0", severity=0, hit_rules=[], max_p_yes=0.2),
    ],
    ids=["unknown", "missing", "no_hit_with_a_hit", "verdict_without_a_hit"],
)
def test_the_confidence_source_must_agree_with_whether_a_hit_was_found(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    with pytest.raises(MessageSchemaError):
        Stage1Store(tmp_path).write_labels(frame(bad))
