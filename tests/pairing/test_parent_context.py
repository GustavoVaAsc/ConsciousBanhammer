import polars as pl

from banhammer.pairing import ParentContext, ParentCounts, resolve_parents
from message_frames import messages_frame, raw_frame

POOL = messages_frame(
    [
        {"message_id": "root", "text": "the root post"},
        {"message_id": "reply", "parent_message_id": "root", "text": "a reply"},
        {"message_id": "orphan", "parent_message_id": "gone", "text": "reply to a raw message"},
        {"message_id": "lost", "parent_message_id": "nowhere", "text": "reply to nothing"},
        {"message_id": "blank", "parent_message_id": "empty", "text": "reply to a blank"},
        {"message_id": "alone", "text": "no parent link"},
    ]
)
RAW = raw_frame(
    [
        {"message_id": "gone", "text": "text of the raw parent"},
        {"message_id": "empty", "text": "   "},
        {"message_id": "root", "text": "the root post"},
    ]
).lazy()


IDS = pl.Series(["root", "reply", "orphan", "lost", "blank", "alone"])


def partitions(pool: pl.DataFrame, **overrides: tuple[int | None, str | None]) -> pl.DataFrame:
    """Message partitions with every message in fold 1, but those in `overrides`."""
    rows = [
        {"message_id": message_id, "fold": 1, "left_out_reason": None}
        | (
            {"fold": overrides[message_id][0], "left_out_reason": overrides[message_id][1]}
            if message_id in overrides
            else {}
        )
        for message_id in pool["message_id"]
    ]
    return pl.DataFrame(
        rows, schema={"message_id": pl.String, "fold": pl.Int64, "left_out_reason": pl.String}
    )


def resolved() -> pl.DataFrame:
    return resolve_parents(IDS, POOL, RAW, partitions(POOL)).frame.sort("message_id")


def row(message_id: str) -> dict[str, object]:
    return resolved().filter(pl.col("message_id") == message_id).to_dicts()[0]


def test_a_parent_inside_the_pool_gives_its_text() -> None:
    assert row("reply") == {
        "message_id": "reply",
        "parent_message_id": "root",
        "parent_channel_id": "discord:c1",
        "parent_text": "the root post",
        "context_source": "reply_link",
    }


def test_an_orphaned_parent_is_looked_up_in_the_raw_messages() -> None:
    assert row("orphan")["parent_text"] == "text of the raw parent"
    assert row("orphan")["parent_message_id"] == "gone"
    assert row("orphan")["context_source"] == "reply_link"


def test_a_parent_found_nowhere_means_no_context() -> None:
    assert row("lost") == {
        "message_id": "lost",
        "parent_message_id": None,
        "parent_channel_id": None,
        "parent_text": None,
        "context_source": "none",
    }


def test_a_blank_parent_means_no_context() -> None:
    assert row("blank")["parent_text"] is None
    assert row("blank")["context_source"] == "none"


def test_a_message_without_a_parent_link_has_no_context() -> None:
    assert row("alone")["context_source"] == "none"
    assert row("root")["context_source"] == "none"


def test_only_the_requested_messages_are_resolved() -> None:
    result = resolve_parents(pl.Series(["reply"]), POOL, RAW, partitions(POOL))
    assert result.frame["message_id"].to_list() == ["reply"]


def test_the_counts_say_where_each_parent_came_from() -> None:
    counts = resolve_parents(IDS, POOL, RAW, partitions(POOL)).counts
    assert counts == ParentCounts(
        messages=6,
        linked=4,
        from_pool=1,
        from_raw=1,
        missing=1,
        blank=1,
        other_channel=0,
        group_cut=0,
        twin_in_other_fold=0,
        unassigned=0,
    )


def test_a_raw_parent_carries_its_channel() -> None:
    assert row("orphan")["parent_channel_id"] == "discord:c1"


def other_channel_context() -> ParentContext:
    pool = messages_frame(
        [
            {"message_id": "child", "parent_message_id": "far", "channel_id": "discord:c1"},
            {"message_id": "poolfar", "parent_message_id": "near", "channel_id": "discord:c1"},
            {"message_id": "near", "channel_id": "discord:c2", "text": "a pool parent elsewhere"},
        ]
    )
    raw = raw_frame(
        [{"message_id": "far", "channel_id": "discord:c2", "text": "a parent elsewhere"}]
    ).lazy()
    return resolve_parents(pl.Series(["child", "poolfar"]), pool, raw, partitions(pool))


def test_a_parent_from_another_channel_means_no_context() -> None:
    context = other_channel_context()
    assert context.frame["context_source"].to_list() == ["none", "none"]
    assert context.frame["parent_text"].to_list() == [None, None]
    assert context.counts.other_channel == 2


def test_a_parent_cut_out_of_its_duplicate_group_means_no_context() -> None:
    pool = messages_frame(
        [
            {"message_id": "root", "text": "the root post"},
            {"message_id": "reply", "parent_message_id": "root"},
        ]
    )
    cut = partitions(pool, root=(None, "group_cut"))
    context = resolve_parents(pl.Series(["reply"]), pool, RAW, cut)
    assert context.frame["context_source"].to_list() == ["none"]
    assert context.counts.group_cut == 1


def test_a_parent_left_out_as_a_command_still_gives_context() -> None:
    pool = messages_frame(
        [
            {"message_id": "root", "text": "the root post"},
            {"message_id": "reply", "parent_message_id": "root"},
        ]
    )
    excluded = partitions(pool, root=(None, "command_only"))
    context = resolve_parents(pl.Series(["reply"]), pool, RAW, excluded)
    assert context.frame["context_source"].to_list() == ["reply_link"]
    assert context.counts.unassigned == 1


def test_a_raw_only_parent_with_the_text_of_a_pool_message_in_another_fold_is_dropped() -> None:
    twin = messages_frame([{"message_id": "twin", "text": "text of the raw parent"}])
    pool = pl.concat([POOL, twin])
    placed = partitions(pool, twin=(2, None))
    context = resolve_parents(IDS, pool, RAW, placed)
    orphan = context.frame.filter(pl.col("message_id") == "orphan").to_dicts()[0]
    assert orphan["context_source"] == "none"
    assert orphan["parent_text"] is None
    assert context.counts.twin_in_other_fold == 1
    assert context.counts.from_raw == 0


def test_a_raw_only_parent_whose_twin_is_in_the_same_fold_stays() -> None:
    twin = messages_frame([{"message_id": "twin", "text": "text of the raw parent"}])
    pool = pl.concat([POOL, twin])
    context = resolve_parents(IDS, pool, RAW, partitions(pool))
    assert context.counts.twin_in_other_fold == 0
    assert context.counts.from_raw == 1
