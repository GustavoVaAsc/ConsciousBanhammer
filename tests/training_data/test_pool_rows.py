import polars as pl
import pytest

from banhammer.models import ExampleRole
from banhammer.training_data import TrainingDataBuildError
from banhammer.training_data.pool_rows import PoolRows

MESSAGE = "discord:0123456789abcdef:11"
DUPLICATED_PAIRS = (f"alpha|{MESSAGE}", f"alpha|{MESSAGE}", f"beta|{MESSAGE}")


def rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "pair_id": [f"alpha|{MESSAGE}", f"beta|{MESSAGE}"],
            "ruleset_id": ["alpha", "beta"],
            "message_id": [MESSAGE, MESSAGE],
            "language": ["en", "en"],
            "fold": [1, 2],
            "role": ["test", "train"],
            "ruleset_heldout": [True, False],
            "parent_text": [None, "<parent>"],
            "verdict": ["V0", "V1"],
            "severity": [0, 1],
            "rule_ids": [[], ["beta-01"]],
            "label_origin": ["lead", "lead"],
        },
        schema_overrides={"parent_text": pl.String, "rule_ids": pl.List(pl.String)},
    )


def sampling(*pair_ids: str) -> pl.DataFrame:
    return pl.DataFrame(
        {"pair_id": list(pair_ids), "source": "random", "inclusion_probability": 0.25}
    )


def messages(*ids: str) -> pl.DataFrame:
    return pl.DataFrame({"message_id": list(ids), "text": [f"<{value}>" for value in ids]})


def channels(*ids: str) -> pl.DataFrame:
    return pl.DataFrame({"message_id": list(ids), "channel_id": "channel-1"})


def pool(
    sampled: pl.DataFrame | None = None,
    texts: pl.DataFrame | None = None,
    where: pl.DataFrame | None = None,
) -> PoolRows:
    both = sampling(f"alpha|{MESSAGE}", f"beta|{MESSAGE}")
    return PoolRows(
        both if sampled is None else sampled,
        messages(MESSAGE) if texts is None else texts,
        channels(MESSAGE) if where is None else where,
    )


def test_each_row_becomes_one_draft_in_order_with_its_side_table_values() -> None:
    drafts = pool().drafts(rows())
    assert [draft.pair_id for draft in drafts] == [f"alpha|{MESSAGE}", f"beta|{MESSAGE}"]
    assert [draft.role for draft in drafts] == [ExampleRole.TEST, ExampleRole.TRAIN]
    assert {draft.channel_id for draft in drafts} == {"channel-1"}
    assert {draft.inclusion_probability for draft in drafts} == {0.25}
    assert drafts[0].message.parent is None
    assert drafts[1].message.parent == "<parent>"


@pytest.mark.parametrize(
    ("table", "name"), [("sampled", "sampling"), ("texts", "messages"), ("where", "channels")]
)
def test_a_row_with_no_entry_in_a_side_table_stops_the_build_naming_the_table(
    table: str, name: str
) -> None:
    empty = {
        "sampled": sampling(f"alpha|{MESSAGE}"),
        "texts": messages("discord:0123456789abcdef:other"),
        "where": channels("discord:0123456789abcdef:other"),
    }
    with pytest.raises(TrainingDataBuildError, match=name):
        pool(**{table: empty[table]}).drafts(rows())


@pytest.mark.parametrize(
    ("table", "name", "twice"),
    [
        (
            "sampled",
            "sampling",
            sampling(f"alpha|{MESSAGE}", f"alpha|{MESSAGE}", f"beta|{MESSAGE}"),
        ),
        ("texts", "messages", messages(MESSAGE, MESSAGE)),
        ("where", "channels", channels(MESSAGE, MESSAGE)),
    ],
)
def test_a_key_twice_in_a_side_table_stops_the_build_instead_of_doubling_rows(
    table: str, name: str, twice: pl.DataFrame
) -> None:
    with pytest.raises(TrainingDataBuildError, match=name):
        pool(**{table: twice}).drafts(rows())


def test_the_error_counts_rows_and_never_quotes_a_text() -> None:
    with pytest.raises(TrainingDataBuildError) as caught:
        pool(texts=messages("discord:0123456789abcdef:other")).drafts(rows())
    assert "2" in str(caught.value)
    assert "<parent>" not in str(caught.value)
