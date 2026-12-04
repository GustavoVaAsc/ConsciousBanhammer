import polars as pl
import pytest

from banhammer.labeling import CandidateRule, CommandClass, InvocationStripper
from judge_double import labeling_settings

KEPT = CommandClass.COMMAND_WITH_CONTENT.value
SOURCE = "judge"


def stripper() -> InvocationStripper:
    return InvocationStripper(CandidateRule(labeling_settings()))


def remainders(texts: list[str]) -> list[str]:
    frame = pl.DataFrame({"text": texts}, schema={"text": pl.String})
    return frame.select(stripper().remainder()).to_series().to_list()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (".t hola amigos", "hola amigos"),
        ("!rep @someone great help", "@someone great help"),
        ("-p some song", "some song"),
        ("m!play some song", "some song"),
        ("P!catch it", "it"),
        ("pls meme  two words", "two words"),
        ("OwO hunt", ""),
        ("  \t!t   hola \n", "hola"),
        ("!say    spaced    inside", "spaced    inside"),
        (".tr ñandú ¿cómo?", "ñandú ¿cómo?"),
        ("!bass-boost 5 now", "5 now"),
        ("!rep@x y", "@x y"),
        ("!rep<@1>", "<@1>"),
        ("!say:)", ":)"),
        (".t,hola", ",hola"),
        ("-p_x-y z", "z"),
    ],
)
def test_the_prefix_and_the_command_word_are_removed(text: str, expected: str) -> None:
    assert remainders([text]) == [expected]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("!p https://example.com/watch?v=1", "https://example.com/watch?v=1"),
        (".t <@123456789> hi", "<@123456789> hi"),
        ("!rep <@123456789>", "<@123456789>"),
        ("!say :) hola", ":) hola"),
    ],
)
def test_links_and_mentions_after_the_command_stay(text: str, expected: str) -> None:
    assert remainders([text]) == [expected]


@pytest.mark.parametrize("text", ["!rep", "!rep   ", ".t\n", "m!skip", "pls meme", "  !x  "])
def test_a_command_with_nothing_after_it_has_an_empty_remainder(text: str) -> None:
    assert remainders([text]) == [""]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (".t hola", ".t"),
        ("  m!play x", "m!play"),
        ("pls meme  two", "pls meme"),
        ("!rep@x y", "!rep"),
        (".t,hola", ".t"),
        ("!bass-boost 5", "!bass-boost"),
        ("say !hi", None),
    ],
)
def test_the_invocation_is_what_the_remainder_lost(text: str, expected: str | None) -> None:
    frame = pl.DataFrame({"text": [text]}, schema={"text": pl.String})
    assert frame.select(stripper().invocation()).to_series().to_list() == [expected]


def test_the_candidate_rule_does_not_change_with_the_shorter_command_word() -> None:
    rule = CandidateRule(labeling_settings())
    texts = ["!rep@x y", "!rep<@1>", "!say:)", ".t,hola", "!1", "hello", "m!play x", "pls meme"]
    frame = pl.DataFrame({"text": texts})
    flags = frame.select(rule.expression()).to_series().to_list()
    assert flags == [True, True, True, True, False, False, True, True]


def test_only_the_start_of_the_message_is_an_invocation() -> None:
    assert remainders(["say !hi there"]) == ["say !hi there"]


def flags_for(ids: list[str], classes: list[str | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": ids,
            "is_candidate": [True] * len(ids),
            "command_class": classes,
            "answer_source": [SOURCE] * len(ids),
        }
    )


def test_only_kept_commands_get_texts_and_the_others_keep_their_flags() -> None:
    messages = pl.DataFrame(
        {
            "message_id": ["a", "b", "c", "d"],
            "text": [".t hola", "!play song", ".gracias", "!x text"],
        }
    )
    flags = flags_for(["a", "b", "c", "d"], [KEPT, "command_only", "not_command", None])
    result = stripper().strip(messages, flags)
    assert result.flags.equals(flags)
    assert result.texts.to_dict(as_series=False) == {
        "message_id": ["a"],
        "text": ["hola"],
        "invocation": [".t"],
    }
    assert result.emptied == 0


def test_a_kept_command_with_no_text_is_reclassed_and_gets_no_text() -> None:
    messages = pl.DataFrame({"message_id": ["a", "b"], "text": [".t   ", ".t hi"]})
    result = stripper().strip(messages, flags_for(["a", "b"], [KEPT, KEPT]))
    assert result.flags["command_class"].to_list() == ["command_only", KEPT]
    assert result.flags["answer_source"].to_list() == [SOURCE, SOURCE]
    assert result.emptied == 1
    assert result.flags.columns == ["message_id", "is_candidate", "command_class", "answer_source"]
    assert result.texts["message_id"].to_list() == ["b"]


def test_the_texts_follow_the_flags_when_the_pool_is_in_another_order() -> None:
    messages = pl.DataFrame({"message_id": ["b", "a"], "text": [".t two", ".t one"]})
    result = stripper().strip(messages, flags_for(["a", "b"], [KEPT, KEPT]))
    assert result.texts.to_dict(as_series=False) == {
        "message_id": ["a", "b"],
        "text": ["one", "two"],
        "invocation": [".t", ".t"],
    }
