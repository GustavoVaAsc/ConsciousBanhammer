import polars as pl
import pytest

from banhammer.evaluation import (
    Column,
    InvalidFrameError,
    OptionalColumn,
    SamplingColumn,
    attach_sampling,
)
from evaluation_frames import prediction_frame, with_sampling


def sampling(rows: list[tuple[str, str | None, float | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            SamplingColumn.PAIR_ID: [pair for pair, _, _ in rows],
            SamplingColumn.SOURCE: [source for _, source, _ in rows],
            SamplingColumn.INCLUSION_PROBABILITY: [probability for _, _, probability in rows],
        },
        schema={
            SamplingColumn.PAIR_ID: pl.String,
            SamplingColumn.SOURCE: pl.String,
            SamplingColumn.INCLUSION_PROBABILITY: pl.Float64,
        },
    )


def frame() -> pl.DataFrame:
    return prediction_frame([{}, {}, {}])


def test_the_weight_is_the_inverse_of_the_inclusion_probability_and_the_source_is_joined() -> None:
    table = sampling([("p2", "civil", 1.0), ("p0", "discord", 0.25), ("p1", "mined", 0.5)])
    joined = attach_sampling(frame(), table)
    assert joined[Column.PAIR_ID].to_list() == ["p0", "p1", "p2"]
    assert joined[OptionalColumn.WEIGHT].to_list() == [4.0, 2.0, 1.0]
    assert joined[OptionalColumn.SOURCE].to_list() == ["discord", "mined", "civil"]


def test_pairs_of_the_pool_that_the_frame_does_not_hold_are_ignored() -> None:
    table = sampling([("p0", "a", 0.5), ("p1", "a", 0.5), ("p2", "a", 0.5), ("p9", "b", 0.1)])
    assert attach_sampling(frame(), table).height == 3


def test_a_pair_without_a_sampling_row_is_rejected_by_count() -> None:
    table = sampling([("p0", "a", 0.5)])
    with pytest.raises(InvalidFrameError, match="2 pair"):
        attach_sampling(frame(), table)


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.5, float("nan"), float("inf"), None])
def test_an_inclusion_probability_outside_zero_one_is_rejected(bad: float | None) -> None:
    table = sampling([("p0", "a", bad), ("p1", "a", 0.5), ("p2", "a", 0.5)])
    with pytest.raises(InvalidFrameError, match="inclusion_probability"):
        attach_sampling(frame(), table)


@pytest.mark.parametrize("bad", [None, ""])
def test_a_missing_source_is_rejected(bad: str | None) -> None:
    table = sampling([("p0", bad, 0.5), ("p1", "a", 0.5), ("p2", "a", 0.5)])
    with pytest.raises(InvalidFrameError, match="source"):
        attach_sampling(frame(), table)


def test_a_repeated_pair_id_in_the_table_is_rejected() -> None:
    table = sampling([("p0", "a", 0.5), ("p0", "a", 0.5), ("p1", "a", 0.5), ("p2", "a", 0.5)])
    with pytest.raises(InvalidFrameError, match="repeated"):
        attach_sampling(frame(), table)


def test_a_table_without_a_column_is_rejected() -> None:
    table = sampling([("p0", "a", 0.5)]).drop(SamplingColumn.SOURCE)
    with pytest.raises(InvalidFrameError, match="lacks columns"):
        attach_sampling(frame(), table)


def test_a_frame_that_has_a_weight_already_is_rejected() -> None:
    table = sampling([("p0", "a", 0.5), ("p1", "a", 0.5), ("p2", "a", 0.5)])
    with pytest.raises(InvalidFrameError, match="already"):
        attach_sampling(with_sampling(frame(), weights=[1.0, 1.0, 1.0]), table)


def test_a_frame_that_has_a_source_already_is_rejected() -> None:
    table = sampling([("p0", "a", 0.5), ("p1", "a", 0.5), ("p2", "a", 0.5)])
    with pytest.raises(InvalidFrameError, match="already: source"):
        attach_sampling(with_sampling(frame(), sources=["a", "a", "a"]), table)
