import polars as pl
import pytest

from banhammer.labeling import CandidateRule
from judge_double import labeling_settings


def candidates(texts: list[str], **overrides: object) -> list[bool]:
    rule = CandidateRule(labeling_settings(**overrides))
    frame = pl.DataFrame({"text": texts}, schema={"text": pl.String})
    return frame.select(rule.expression()).to_series().to_list()


def test_the_expression_is_named_is_candidate() -> None:
    frame = pl.DataFrame({"text": ["!x"]})
    assert frame.select(CandidateRule(labeling_settings()).expression()).columns == ["is_candidate"]


@pytest.mark.parametrize(
    "text",
    [
        "m!p",
        "m!play x",
        "M!SKIP",
        "p!catch",
        "t!daily",
        "k!help",
        "e!help",
        "ml!play",
        "  m!s\n",
        "abc!x",
        "m!1",
        "m!ñandú",
        "\tpls meme",
        "pls Help",
        "PLS meme",
        "owo hunt",
        "OwO battle",
    ],
)
def test_letter_prefix_and_word_prefix_commands_are_candidates(text: str) -> None:
    assert candidates([text]) == [True]


@pytest.mark.parametrize(
    "text",
    [
        "ok! ",
        "ok!",
        "ya!",
        "si!",
        "no! jaja",
        "no!! jaja",
        "xd!!",
        "ok! vamos",
        "abcd!x",
        "ñ!x",
        "m !x",
        "!",
        "a.m.",
        "e-mail",
        "i+d",
        "s?x",
        "plsmeme",
        "pls",
        "pls 5",
        "pls  help",
        "owo",
        "owoo hunt",
        "please help",
        "hola pls meme",
        "super owo hunt",
        "pls.meme",
        "pls-meme",
    ],
)
def test_ordinary_chat_is_not_a_candidate(text: str) -> None:
    assert candidates([text]) == [False]


def test_the_letter_count_bound_is_a_setting() -> None:
    assert candidates(["abc!x", "ab!x", "a!x"], letter_prefix_max_letters=2) == [False, True, True]
    assert candidates(["abc!x"], letter_prefix_max_letters=3) == [True]


def test_the_letter_prefix_symbols_are_a_setting() -> None:
    texts = ["m!p", "m?p", "m$p", "m.p"]
    only_bang = candidates(texts, letter_prefix_symbols=("!",), command_prefixes=("/",))
    assert only_bang == [True, False, False, False]
    bang_and_dollar = candidates(texts, letter_prefix_symbols=("!", "$"), command_prefixes=("/",))
    assert bang_and_dollar == [True, False, True, False]


def test_a_regex_character_among_the_symbols_is_taken_literally() -> None:
    texts = ["m^p", "m]p", "m\\p", "m-p", "map"]
    flags = candidates(texts, letter_prefix_symbols=("^", "]", "\\"), command_prefixes=("/",))
    assert flags == [True, True, True, False, False]


def test_the_word_prefixes_are_a_setting() -> None:
    texts = ["pls meme", "owo hunt", "foo bar"]
    assert candidates(texts, word_prefixes=("foo",)) == [False, False, True]
    assert candidates(texts, word_prefixes=("pls", "owo", "foo")) == [True, True, True]


def test_a_symbol_prefix_followed_by_a_letter_is_still_a_candidate() -> None:
    assert candidates(["!play", "-p song", "=D", "- hola", "?"]) == [
        True,
        True,
        True,
        False,
        False,
    ]


def test_a_hyphen_ampersand_or_tilde_among_the_symbols_is_taken_literally() -> None:
    texts = ["m-p", "m&p", "m~p", "m--p", "m!p", "map"]
    flags = candidates(texts, letter_prefix_symbols=("-", "&", "~"), command_prefixes=("/",))
    assert flags == [True, True, True, False, False, False]


def test_a_hyphen_symbol_alone_does_not_match_a_letter_range() -> None:
    flags = candidates(["m-p", "mbp", "m.p"], letter_prefix_symbols=("-",), command_prefixes=("/",))
    assert flags == [True, False, False]
