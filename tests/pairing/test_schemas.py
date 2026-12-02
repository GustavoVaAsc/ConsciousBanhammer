import polars as pl
import pytest

from banhammer.messages import MessageSchemaError, validate_frame
from banhammer.pairing import MessagePartitionsSchema, PairsSchema, RulesetPartitionsSchema
from pairing_frames import valid_artifacts


def test_the_consistent_artifacts_satisfy_every_schema() -> None:
    artifacts = valid_artifacts()
    validate_frame(PairsSchema, artifacts.pairs)
    validate_frame(RulesetPartitionsSchema, artifacts.ruleset_partitions)
    validate_frame(MessagePartitionsSchema, artifacts.message_partitions)


def with_parent(parent_id: str | None, parent_text: str | None, context: str) -> pl.DataFrame:
    pairs = valid_artifacts().pairs
    first = pl.col("pair_id") == pairs["pair_id"][0]
    return pairs.with_columns(
        parent_message_id=pl.when(first)
        .then(pl.lit(parent_id))
        .otherwise(pl.col("parent_message_id")),
        parent_channel_id=pl.when(first)
        .then(pl.lit(None if parent_id is None else "ch-parent"))
        .otherwise(pl.col("parent_channel_id")),
        parent_text=pl.when(first).then(pl.lit(parent_text)).otherwise(pl.col("parent_text")),
        context_source=pl.when(first).then(pl.lit(context)).otherwise(pl.col("context_source")),
    )


def test_a_pair_with_a_parent_has_reply_link_context() -> None:
    validate_frame(PairsSchema, with_parent("p", "the parent", "reply_link"))


@pytest.mark.parametrize(
    ("parent_id", "parent_text", "context"),
    [
        ("p", "the parent", "none"),
        (None, None, "reply_link"),
        ("p", None, "none"),
        (None, "the parent", "reply_link"),
        ("p", "", "reply_link"),
    ],
)
def test_parent_id_parent_text_and_context_must_agree(
    parent_id: str | None, parent_text: str | None, context: str
) -> None:
    with pytest.raises(MessageSchemaError):
        validate_frame(PairsSchema, with_parent(parent_id, parent_text, context))


def test_a_pair_id_must_name_its_ruleset_and_message() -> None:
    pairs = valid_artifacts().pairs.with_columns(pair_id=pl.col("pair_id") + "x")
    with pytest.raises(MessageSchemaError, match="pair_id_names_its_parts"):
        validate_frame(PairsSchema, pairs)


def test_a_message_is_paired_once_with_each_ruleset() -> None:
    pairs = valid_artifacts().pairs
    with pytest.raises(MessageSchemaError):
        validate_frame(PairsSchema, pl.concat([pairs, pairs]))


@pytest.mark.parametrize("partition", ["train", "fold_0", "fold_", "Test", "fold_1 "])
def test_a_partition_must_be_test_or_a_numbered_fold(partition: str) -> None:
    pairs = valid_artifacts().pairs.with_columns(partition=pl.lit(partition))
    with pytest.raises(MessageSchemaError, match="partition"):
        validate_frame(PairsSchema, pairs)


def test_a_language_must_be_english_or_spanish() -> None:
    rulesets = valid_artifacts().ruleset_partitions.with_columns(language=pl.lit("fr"))
    with pytest.raises(MessageSchemaError, match="language"):
        validate_frame(RulesetPartitionsSchema, rulesets)


@pytest.mark.parametrize("reason", ["no_ruleset", "group_cut", "command_only"])
def test_a_message_may_be_left_out_of_every_partition_with_a_reason(reason: str) -> None:
    messages = valid_artifacts().message_partitions.with_columns(
        partition=pl.lit(None, dtype=pl.String), left_out_reason=pl.lit(reason)
    )
    validate_frame(MessagePartitionsSchema, messages)


def test_a_message_left_out_without_a_reason_is_rejected() -> None:
    messages = valid_artifacts().message_partitions.with_columns(
        partition=pl.lit(None, dtype=pl.String)
    )
    with pytest.raises(MessageSchemaError):
        validate_frame(MessagePartitionsSchema, messages)


def test_a_message_with_a_partition_and_a_reason_is_rejected() -> None:
    messages = valid_artifacts().message_partitions.with_columns(
        left_out_reason=pl.lit("group_cut")
    )
    with pytest.raises(MessageSchemaError):
        validate_frame(MessagePartitionsSchema, messages)


def test_an_unknown_left_out_reason_is_rejected() -> None:
    messages = valid_artifacts().message_partitions.with_columns(
        partition=pl.lit(None, dtype=pl.String), left_out_reason=pl.lit("because")
    )
    with pytest.raises(MessageSchemaError):
        validate_frame(MessagePartitionsSchema, messages)


def test_a_parent_without_a_channel_is_rejected() -> None:
    pairs = with_parent("p", "the parent", "reply_link").with_columns(
        parent_channel_id=pl.lit(None, dtype=pl.String)
    )
    with pytest.raises(MessageSchemaError):
        validate_frame(PairsSchema, pairs)


def test_the_schema_error_never_quotes_a_parent_text() -> None:
    private_text = "a private_text parent text"
    with pytest.raises(MessageSchemaError) as raised:
        validate_frame(PairsSchema, with_parent("p", private_text, "none"))
    assert private_text not in str(raised.value)
