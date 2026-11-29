import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from banhammer.messages import (
    DiscordUnveiledAdapter,
    IngestReport,
    RawMessageSchema,
    SourceFormatError,
    validate_frame,
)
from banhammer.messages.constants import IdKind
from banhammer.messages.opaque_ids import opaque_id

SOURCE = "test/unveiled"
SERVER = "757913511656554497"
OTHER_SERVER = "1025957521879486485"
CHANNEL = "849049727223070760"
OTHER_CHANNEL = "850383322408550430"
AUTHOR_NAME = "Anthony Reilly"
AVATAR = "avatar-marker"
EMBED_TEXT = "embed-only-marker"
QUOTED_TEXT = "quoted-parent-marker"
CHANNEL_NAME = "general-chat-marker"
NO_MENTIONS = {
    "<discord-media>": 0,
    "<discord-invite>": 0,
    "<discord-link>": 0,
    "<@user>": 0,
    "<@role>": 0,
    "<#channel>": 0,
}
LEAKS = (AUTHOR_NAME, AVATAR, EMBED_TEXT, QUOTED_TEXT, CHANNEL_NAME, SERVER, CHANNEL)


def message(message_id: str, **fields: object) -> dict[str, object]:
    base: dict[str, object] = {
        "type": 0,
        "content": f"text of {message_id}",
        "mentions": [],
        "mention_roles": [],
        "attachments": [{"url": "https://cdn.example/file.png"}],
        "embeds": [{"description": EMBED_TEXT}],
        "timestamp": "2025-03-01T10:00:00.256000+00:00",
        "edited_timestamp": None,
        "flags": 0,
        "components": [],
        "id": message_id,
        "channel_id": CHANNEL,
        "author": {
            "id": "author-marker",
            "username": AUTHOR_NAME,
            "avatar": AVATAR,
            "discriminator": "0",
            "bot": False,
        },
        "pinned": False,
        "mention_everyone": False,
        "tts": False,
        "channel_name": CHANNEL_NAME,
        "is_bot": False,
    }
    return base | fields


def reply(message_id: str, parent: str, **fields: object) -> dict[str, object]:
    reference = {"type": 0, "channel_id": CHANNEL, "message_id": parent, "guild_id": SERVER}
    quoted = {"id": parent, "content": QUOTED_TEXT, "author": {"username": AUTHOR_NAME}}
    return message(message_id, message_reference=reference, referenced_message=quoted, **fields)


def write_server(directory: Path, server: str, rows: Sequence[dict[str, object] | str]) -> Path:
    path = directory / f"{server}.json"
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def adapter_for(*paths: Path) -> DiscordUnveiledAdapter:
    return DiscordUnveiledAdapter(list(paths), SOURCE)


def server_prefix(server: str = SERVER) -> str:
    return f"discord:{opaque_id(IdKind.SERVER, server)}"


def basic_server(tmp_path: Path) -> Path:
    return write_server(
        tmp_path,
        SERVER,
        [
            message("aaaaaaaaaaaa"),
            reply("bbbbbbbbbbbb", "aaaaaaaaaaaa", is_bot=True, channel_id=OTHER_CHANNEL),
            message("cccccccccccc", content=None, is_bot=None),
        ],
    )


def test_scan_maps_the_source_to_the_raw_schema(tmp_path: Path) -> None:
    frame = adapter_for(basic_server(tmp_path)).scan().collect()
    validate_frame(RawMessageSchema, frame)
    prefix = server_prefix()
    assert frame["message_id"].to_list() == [
        f"{prefix}:aaaaaaaaaaaa",
        f"{prefix}:bbbbbbbbbbbb",
        f"{prefix}:cccccccccccc",
    ]
    assert frame["parent_message_id"].to_list() == [None, f"{prefix}:aaaaaaaaaaaa", None]
    assert frame["source"].unique().to_list() == [SOURCE]
    assert frame["platform"].unique().to_list() == ["discord"]
    assert frame["is_bot"].to_list() == [False, True, None]
    assert frame["text"].to_list() == ["text of aaaaaaaaaaaa", "text of bbbbbbbbbbbb", ""]


def test_the_output_has_exactly_the_raw_schema_columns(tmp_path: Path) -> None:
    frame = adapter_for(basic_server(tmp_path)).scan().collect()
    assert frame.columns == list(RawMessageSchema.to_schema().columns)


def test_fields_the_project_does_not_need_never_reach_the_output(tmp_path: Path) -> None:
    frame = adapter_for(basic_server(tmp_path)).scan().collect()
    cells = " ".join(str(value) for row in frame.iter_rows() for value in row)
    for leak in LEAKS:
        assert leak not in cells


def test_raw_channel_and_server_ids_are_replaced_by_opaque_ids_that_still_group(
    tmp_path: Path,
) -> None:
    frame = adapter_for(basic_server(tmp_path)).scan().collect()
    assert frame["channel_id"].to_list() == [
        f"discord:{opaque_id(IdKind.CHANNEL, CHANNEL)}",
        f"discord:{opaque_id(IdKind.CHANNEL, OTHER_CHANNEL)}",
        f"discord:{opaque_id(IdKind.CHANNEL, CHANNEL)}",
    ]
    assert frame["channel_id"][0] == frame["channel_id"][2] != frame["channel_id"][1]


def test_a_message_id_shared_by_two_servers_stays_unique(tmp_path: Path) -> None:
    first = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa")])
    second = write_server(tmp_path, OTHER_SERVER, [message("aaaaaaaaaaaa")])
    frame = adapter_for(first, second).scan().collect()
    validate_frame(RawMessageSchema, frame)
    assert frame["message_id"].n_unique() == 2
    assert frame.height == 2


def test_a_reply_joins_its_parent_inside_the_same_server_only(tmp_path: Path) -> None:
    first = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa")])
    second = write_server(tmp_path, OTHER_SERVER, [reply("bbbbbbbbbbbb", "aaaaaaaaaaaa")])
    frame = adapter_for(first, second).scan().collect()
    child = frame.filter(pl.col("parent_message_id").is_not_null()).row(0, named=True)
    assert child["parent_message_id"] == f"{server_prefix(OTHER_SERVER)}:aaaaaaaaaaaa"
    assert child["parent_message_id"] not in frame["message_id"].to_list()


def test_a_reference_without_a_message_id_or_with_an_empty_one_is_no_parent(
    tmp_path: Path,
) -> None:
    no_target = message("aaaaaaaaaaaa", message_reference={"type": 0, "guild_id": SERVER})
    empty_target = message("bbbbbbbbbbbb", message_reference={"message_id": ""})
    path = write_server(tmp_path, SERVER, [no_target, empty_target])
    frame = adapter_for(path).scan().collect()
    assert frame["parent_message_id"].to_list() == [None, None]


def test_timestamps_become_utc_microseconds_with_or_without_fractions(tmp_path: Path) -> None:
    rows = [
        message("aaaaaaaaaaaa", timestamp="2025-03-01T10:00:00.256000+00:00"),
        message("bbbbbbbbbbbb", timestamp="2025-03-01T10:00:00+00:00"),
        message("cccccccccccc", timestamp="2025-03-01T12:00:00+02:00"),
    ]
    frame = adapter_for(write_server(tmp_path, SERVER, rows)).scan().collect()
    assert frame["timestamp"].dtype == pl.Datetime("us", "UTC")
    assert frame["timestamp"].to_list() == [
        datetime(2025, 3, 1, 10, 0, 0, 256000, tzinfo=UTC),
        datetime(2025, 3, 1, 10, tzinfo=UTC),
        datetime(2025, 3, 1, 10, tzinfo=UTC),
    ]


def test_objects_with_different_optional_keys_are_read_together(tmp_path: Path) -> None:
    rows = [
        message("aaaaaaaaaaaa", reactions=[{"emoji": {"name": "x"}, "count": 1}]),
        message("bbbbbbbbbbbb", thread={"id": "1", "name": "t"}, sticker_items=[{"id": "2"}]),
        message("cccccccccccc", webhook_id="9", interaction={"id": "3"}),
    ]
    frame = adapter_for(write_server(tmp_path, SERVER, rows)).scan().collect()
    assert frame.height == 3


def test_several_files_are_concatenated(tmp_path: Path) -> None:
    first = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa"), message("bbbbbbbbbbbb")])
    second = write_server(tmp_path, OTHER_SERVER, [message("cccccccccccc")])
    assert adapter_for(first, second).scan().collect().height == 3


def test_the_scan_is_lazy(tmp_path: Path) -> None:
    path = write_server(tmp_path, SERVER, ["not json at all"])
    assert isinstance(adapter_for(path).scan(), pl.LazyFrame)


def test_no_files_a_missing_file_and_another_format_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceFormatError, match="no source files"):
        adapter_for().scan()
    with pytest.raises(SourceFormatError, match=r"1 source file\(s\) not found"):
        adapter_for(tmp_path / "999.json").scan()
    parquet = tmp_path / "part-0.parquet"
    pl.DataFrame({"id": ["a"]}).write_parquet(parquet)
    with pytest.raises(SourceFormatError, match="not a server file"):
        adapter_for(parquet).scan()


@pytest.mark.parametrize("name", ["notes", "\u0661\u0662\u0663", "12 3", "empty_123"])
def test_a_file_name_that_is_not_a_server_id_is_rejected(tmp_path: Path, name: str) -> None:
    path = write_server(tmp_path, name, [message("aaaaaaaaaaaa")])
    with pytest.raises(SourceFormatError, match="server id") as raised:
        adapter_for(path).scan()
    assert name not in str(raised.value)


def test_user_mentions_in_hashed_and_numeric_form_roles_channels_and_links_are_replaced(
    tmp_path: Path,
) -> None:
    content = (
        "<@3a5b7a3f6f7d> hi <@!123456789012345678> and <@&849049727223070760> in "
        "<#849049727223070760> see https://discord.com/channels/757913511656554497/"
        "1229473354986295386/1304870961375481918 and @plain and <@3a5b7a3f6f7d>"
    )
    path = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa", content=content)])
    adapter = adapter_for(path)
    text = adapter.scan().collect()["text"][0]
    assert (
        text
        == "<@user> hi <@user> and <@role> in <#channel> see <discord-link> and @plain and <@user>"
    )
    assert adapter.report().mentions_replaced == {
        **NO_MENTIONS,
        "<discord-link>": 1,
        "<@user>": 3,
        "<@role>": 1,
        "<#channel>": 1,
    }


def test_the_report_counts_rows_oversize_rows_and_replaced_mentions(tmp_path: Path) -> None:
    rows = [
        message("aaaaaaaaaaaa", content="<@3a5b7a3f6f7d> short"),
        message("bbbbbbbbbbbb", content="x" * 4000),
        message("cccccccccccc", content="y" * 4001 + " <@3a5b7a3f6f7d>"),
    ]
    adapter = adapter_for(write_server(tmp_path, SERVER, rows))
    assert adapter.report() == IngestReport(
        rows=2,
        dropped_oversize=1,
        mentions_replaced={**NO_MENTIONS, "<@user>": 1},
    )
    texts = adapter.scan().collect()["text"]
    assert texts.len() == 2
    assert texts[1] == "x" * 4000


def test_the_report_counts_across_files(tmp_path: Path) -> None:
    first = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa"), message("bbbbbbbbbbbb")])
    second = write_server(tmp_path, OTHER_SERVER, [message("aaaaaaaaaaaa", content="z" * 4001)])
    report = adapter_for(first, second).report()
    assert (report.rows, report.dropped_oversize) == (2, 1)


def test_unparseable_timestamps_fail_the_report_with_the_column_and_a_count_only(
    tmp_path: Path,
) -> None:
    source_value = "SECRET-not-a-timestamp"
    rows = [message("aaaaaaaaaaaa"), message("bbbbbbbbbbbb", timestamp=source_value)]
    with pytest.raises(SourceFormatError, match=r"'timestamp': 1 value") as raised:
        adapter_for(write_server(tmp_path, SERVER, rows)).report()
    assert source_value not in str(raised.value)


def test_a_missing_timestamp_is_not_blamed_on_parsing(tmp_path: Path) -> None:
    rows = [message("aaaaaaaaaaaa", timestamp=None)]
    assert adapter_for(write_server(tmp_path, SERVER, rows)).report().rows == 1


def test_a_malformed_line_fails_with_the_error_class_only(tmp_path: Path) -> None:
    marker = "source-value-that-must-not-leak"
    broken = f'{{"content": "{marker}" "content": "{marker}"}}'
    path = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa"), broken])
    with pytest.raises(SourceFormatError) as raised:
        adapter_for(path).report()
    assert marker not in str(raised.value)
    assert str(path) not in str(raised.value)
    assert str(raised.value) == "ComputeError, in source file 1 of 1"
    assert raised.value.__suppress_context__


def write_truncated_server(directory: Path, server: str, kept: int, marker: str) -> Path:
    complete = [json.dumps(message(f"{index:012d}")) for index in range(kept)]
    cut = json.dumps(message("zzzzzzzzzzzz", content=marker))[:-40]
    path = directory / f"{server}.json"
    path.write_text("\n".join([*complete, cut]), encoding="utf-8")
    return path


def test_a_final_line_cut_short_is_dropped_and_counted(tmp_path: Path) -> None:
    marker = "source-value-that-must-not-leak"
    adapter = adapter_for(write_truncated_server(tmp_path, SERVER, 3, marker))
    report = adapter.report()
    assert (report.rows, report.dropped_truncated, report.dropped_oversize) == (3, 1, 0)
    assert adapter.scan().collect().height == 3


def test_truncated_lines_are_counted_across_files(tmp_path: Path) -> None:
    first = write_truncated_server(tmp_path, SERVER, 2, "a")
    second = write_truncated_server(tmp_path, OTHER_SERVER, 1, "b")
    report = adapter_for(first, second).report()
    assert (report.rows, report.dropped_truncated) == (3, 2)


def test_more_cut_lines_than_files_fail_with_a_count_only(tmp_path: Path) -> None:
    marker = "source-value-that-must-not-leak"
    cut = json.dumps(message("zzzzzzzzzzzz", content=marker))[:-40]
    rows = [message("aaaaaaaaaaaa"), cut, message("bbbbbbbbbbbb"), cut]
    with pytest.raises(SourceFormatError, match=r"2 line\(s\) .* 1 file") as raised:
        adapter_for(write_server(tmp_path, SERVER, rows)).report()
    assert marker not in str(raised.value)


def test_blank_lines_are_not_records_and_not_counted(tmp_path: Path) -> None:
    rows = [message("aaaaaaaaaaaa"), "", message("bbbbbbbbbbbb")]
    report = adapter_for(write_server(tmp_path, SERVER, rows)).report()
    assert (report.rows, report.dropped_truncated) == (2, 0)


def test_a_failure_names_the_failing_file_position_and_the_error_class_only(
    tmp_path: Path,
) -> None:
    marker = "source-value-that-must-not-leak"
    broken = f'{{"content": "{marker}" "content": "{marker}"}}'
    first = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa")])
    second = write_server(tmp_path, OTHER_SERVER, [broken])
    with pytest.raises(SourceFormatError, match=r"^ComputeError, in source file 2 of 2$") as raised:
        adapter_for(first, second).report()
    assert marker not in str(raised.value)


MEDIA_AND_INVITES = (
    "avatar https://cdn.discordapp.com/avatars/123456789012345678/a1b2c3d4.png?size=256 "
    "file https://cdn.discordapp.com/attachments/849049727223070760/1300000000000000001/pic.png"
    "?ex=1&is=2&hm=3 and media.discordapp.net/attachments/849049727223070760/1/b.jpg "
    "icon [x](https://CDN.DISCORDAPP.COM/icons/757913511656554497/i.png) end"
)
LINKS = (
    "dm https://discord.com/channels/@me/849049727223070760/1300000000000000001 and "
    "discord.com/channels/@me/849049727223070760 and https://discord.com/channels/1/2/3 "
    "but not https://discord.com/channels/@me and not https://discordapp.com/developers"
)
INVITES = (
    "join https://discord.gg/AbC-123 or discord.gg/xyz and https://discord.com/invite/Qw3rty "
    "or https://discordapp.com/invite/abc and https://ptb.discord.com/invite/zzz, not discord.gg/"
)


def only_text(tmp_path: Path, content: str) -> tuple[DiscordUnveiledAdapter, str]:
    path = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa", content=content)])
    adapter = adapter_for(path)
    return adapter, adapter.scan().collect()["text"][0]


def test_cdn_and_media_urls_carrying_user_and_channel_ids_become_a_media_placeholder(
    tmp_path: Path,
) -> None:
    adapter, text = only_text(tmp_path, MEDIA_AND_INVITES)
    assert text == (
        "avatar <discord-media> file <discord-media> and <discord-media> "
        "icon [x](<discord-media>) end"
    )
    for raw in ("123456789012345678", "849049727223070760", "757913511656554497", "hm=3"):
        assert raw not in text
    assert adapter.report().mentions_replaced["<discord-media>"] == 4


def test_direct_message_links_and_channel_links_become_link_placeholders(tmp_path: Path) -> None:
    adapter, text = only_text(tmp_path, LINKS)
    assert text == (
        "dm <discord-link> and <discord-link> and <discord-link> "
        "but not https://discord.com/channels/@me and not https://discordapp.com/developers"
    )
    assert "849049727223070760" not in text
    assert adapter.report().mentions_replaced["<discord-link>"] == 3


def test_invite_links_become_an_invite_placeholder_and_are_counted(tmp_path: Path) -> None:
    adapter, text = only_text(tmp_path, INVITES)
    assert text == (
        "join <discord-invite> or <discord-invite> and <discord-invite> "
        "or <discord-invite> and <discord-invite>, not discord.gg/"
    )
    assert adapter.report().mentions_replaced["<discord-invite>"] == 5


def test_a_missing_channel_id_stays_null_and_fails_the_schema_not_the_scan(
    tmp_path: Path,
) -> None:
    path = write_server(tmp_path, SERVER, [message("aaaaaaaaaaaa", channel_id=None)])
    frame = adapter_for(path).scan().collect()
    assert frame["channel_id"].to_list() == [None]
