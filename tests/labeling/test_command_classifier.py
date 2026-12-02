from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import (
    COMMAND_PROMPT_VERSION,
    Budget,
    CallCache,
    CandidateRule,
    CommandClass,
    CommandClassifier,
    CommandInputError,
    CommandPrompt,
    InvalidShareError,
    InvalidStreakError,
    JudgeClient,
    JudgeRejectedError,
    JudgeTransientError,
    JudgeUnavailableError,
)
from judge_double import (
    MODEL,
    REVISION,
    FakeJudgeBackend,
    answers_command_only_for,
    command_verdict,
    labeling_settings,
)

PREFIXES = ("!", ".", "/", "?", "$", "-", "+", "=", ">")


def messages(*texts: str) -> pl.DataFrame:
    return pl.DataFrame(
        {"message_id": [f"m{i}" for i in range(len(texts))], "text": list(texts)},
        schema={"message_id": pl.String, "text": pl.String},
    )


def judge_over(cache: CallCache, backend: FakeJudgeBackend) -> JudgeClient:
    budget = Budget(1000, cache.cost_of(MODEL, REVISION, COMMAND_PROMPT_VERSION))
    return JudgeClient(backend, cache, budget, labeling_settings())


def classifier_over(
    judge: JudgeClient,
    prefixes: tuple[str, ...] = PREFIXES,
    max_consecutive_invalid: int = 1000,
    max_invalid_share: float = 1.0,
) -> CommandClassifier:
    rule = CandidateRule(labeling_settings(command_prefixes=prefixes))
    return CommandClassifier(
        judge, CommandPrompt(MODEL, REVISION), rule, max_consecutive_invalid, max_invalid_share
    )


def classifier_for(
    tmp_path: Path,
    backend: FakeJudgeBackend,
    max_consecutive_invalid: int = 1000,
    max_invalid_share: float = 1.0,
) -> CommandClassifier:
    judge = judge_over(CallCache(tmp_path / "calls.jsonl"), backend)
    return classifier_over(judge, PREFIXES, max_consecutive_invalid, max_invalid_share)


@pytest.mark.parametrize("prefix", PREFIXES)
def test_every_prefix_followed_by_a_letter_is_a_candidate(tmp_path: Path, prefix: str) -> None:
    backend = FakeJudgeBackend(answers_command_only_for())
    flags = classifier_for(tmp_path, backend).classify(messages(f"{prefix}help"))
    assert flags["is_candidate"].to_list() == [True]
    assert len(backend.requests) == 1


@pytest.mark.parametrize(
    "text",
    [
        "hello !play",
        "!",
        "!!",
        "! play",
        "!1",
        "$5 off",
        "...",
        "-_-",
        "+1",
        "",
        "   ",
        "@user !x",
        "#general",
        "~help",
    ],
)
def test_other_texts_are_not_candidates_and_are_never_sent_to_the_judge(
    tmp_path: Path, text: str
) -> None:
    backend = FakeJudgeBackend(answers_command_only_for())
    flags = classifier_for(tmp_path, backend).classify(messages(text))
    assert flags["is_candidate"].to_list() == [False]
    assert flags["command_class"].to_list() == ["not_command"]
    assert flags["answer_source"].to_list() == ["rule"]
    assert backend.requests == []


@pytest.mark.parametrize("text", ["  !play x", "\n\t/ban x", "!ñandú", "¿?ñ", ".éxito", "-Ωmega"])
def test_leading_whitespace_is_stripped_and_any_unicode_letter_counts(
    tmp_path: Path, text: str
) -> None:
    expected = text.strip()[0] in PREFIXES
    flags = classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for())).classify(
        messages(text)
    )
    assert flags["is_candidate"].to_list() == [expected]


def test_the_prefix_set_is_the_one_given(tmp_path: Path) -> None:
    judge = judge_over(
        CallCache(tmp_path / "calls.jsonl"), FakeJudgeBackend(answers_command_only_for())
    )
    flags = classifier_over(judge, ("!",)).classify(messages("!a", ".a", "/a"))
    assert flags["is_candidate"].to_list() == [True, False, False]


def test_the_judge_answers_decide_and_the_source_says_cache_or_judge(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(answers_command_only_for("!play x"))
    classifier = classifier_for(tmp_path, backend)
    flags = classifier.classify(messages("hola", "!play x", "?que tal", "!play x"))
    assert flags.columns == ["message_id", "is_candidate", "command_class", "answer_source"]
    assert flags["message_id"].to_list() == ["m0", "m1", "m2", "m3"]
    assert flags["is_candidate"].to_list() == [False, True, True, True]
    assert flags["command_class"].to_list() == [
        "not_command",
        "command_only",
        "not_command",
        "command_only",
    ]
    assert flags["answer_source"].to_list() == ["rule", "judge", "judge", "cache"]
    assert len(backend.requests) == 2


def test_each_of_the_three_classes_reaches_the_flags_as_its_value(tmp_path: Path) -> None:
    def respond(request: object) -> str:
        user = request.user  # type: ignore[attr-defined]
        if "!warnings" in user:
            return command_verdict(CommandClass.COMMAND_ONLY)
        if ".t " in user:
            return command_verdict(CommandClass.COMMAND_WITH_CONTENT)
        return command_verdict(CommandClass.NOT_COMMAND)

    pool = messages("!warnings 123", ".t buenos dias", "?why though", "plain talk")
    flags = classifier_for(tmp_path, FakeJudgeBackend(respond)).classify(pool)
    assert flags["command_class"].to_list() == [
        "command_only",
        "command_with_content",
        "not_command",
        "not_command",
    ]
    assert flags["answer_source"].to_list() == ["judge", "judge", "judge", "rule"]
    assert set(flags["command_class"]) == {member.value for member in CommandClass}


def test_letter_prefix_and_word_prefix_messages_are_sent_to_the_judge(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(answers_command_only_for())
    flags = classifier_for(tmp_path, backend).classify(messages("m!play x", "pls meme", "ya! ok"))
    assert flags["is_candidate"].to_list() == [True, True, False]
    assert len(backend.requests) == 2


def test_a_second_run_over_a_warm_cache_needs_no_judge(tmp_path: Path) -> None:
    pool = messages("!a x", "!b x", "talk")
    first = classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for("!a x"))).classify(
        pool
    )
    backend = FakeJudgeBackend(
        answers_command_only_for(), ready=lambda: pytest.fail("judge needed")
    )
    again = classifier_for(tmp_path, backend).classify(pool)
    assert backend.requests == []
    assert again["command_class"].to_list() == first["command_class"].to_list()
    assert again["answer_source"].to_list() == ["cache", "cache", "rule"]


def test_an_empty_frame_gives_an_empty_frame_with_the_columns(tmp_path: Path) -> None:
    flags = classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for())).classify(
        messages()
    )
    assert flags.height == 0
    assert flags.columns == ["message_id", "is_candidate", "command_class", "answer_source"]
    assert flags.schema["is_candidate"] == pl.Boolean


def test_the_dtypes_do_not_depend_on_the_input(tmp_path: Path) -> None:
    flags = classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for())).classify(
        messages("hi")
    )
    assert flags.schema == pl.Schema(
        {
            "message_id": pl.String,
            "is_candidate": pl.Boolean,
            "command_class": pl.String,
            "answer_source": pl.String,
        }
    )


def test_a_frame_without_the_needed_columns_is_refused(tmp_path: Path) -> None:
    classifier = classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for()))
    with pytest.raises(CommandInputError, match="text"):
        classifier.classify(pl.DataFrame({"message_id": ["a"]}))


def test_a_refused_message_is_flagged_null_and_the_run_goes_on(tmp_path: Path) -> None:
    def respond(request: object) -> str:
        if "too long" in request.user:  # type: ignore[attr-defined]
            raise JudgeRejectedError("judge refused the call with status 400")
        return command_verdict(CommandClass.COMMAND_ONLY)

    backend = FakeJudgeBackend(respond)
    flags = classifier_for(tmp_path, backend).classify(messages("!a too long", "!b ok", "plain"))
    assert flags["is_candidate"].to_list() == [True, True, False]
    assert flags["command_class"].to_list() == [None, "command_only", "not_command"]
    assert flags["answer_source"].to_list() == ["rejected", "judge", "rule"]
    again_backend = FakeJudgeBackend(respond)
    again = classifier_for(tmp_path, again_backend).classify(
        messages("!a too long", "!b ok", "plain")
    )
    assert again["answer_source"].to_list() == ["rejected", "cache", "rule"]
    assert len(again_backend.requests) == 1


def test_a_message_whose_attempts_are_exhausted_is_flagged_null_and_not_cached(
    tmp_path: Path,
) -> None:
    def respond(request: object) -> str:
        if "flaky" in request.user:  # type: ignore[attr-defined]
            raise JudgeTransientError("503")
        return command_verdict(CommandClass.NOT_COMMAND)

    cache = CallCache(tmp_path / "calls.jsonl")
    flags = classifier_over(judge_over(cache, FakeJudgeBackend(respond))).classify(
        messages("!flaky one", "!fine")
    )
    assert flags["command_class"].to_list() == [None, "not_command"]
    assert flags["answer_source"].to_list() == ["exhausted", "judge"]
    healthy = FakeJudgeBackend(lambda _r: command_verdict(CommandClass.COMMAND_ONLY))
    again = classifier_over(judge_over(cache, healthy)).classify(messages("!flaky one", "!fine"))
    assert again["answer_source"].to_list() == ["judge", "cache"]


def test_a_judge_that_died_mid_run_stops_the_run_instead_of_nulling_the_rest(
    tmp_path: Path,
) -> None:
    checks = {"count": 0}

    def ready() -> None:
        checks["count"] += 1
        if checks["count"] > 1:
            raise JudgeUnavailableError("down")

    def respond(request: object) -> str:
        raise JudgeTransientError("lost connection")

    backend = FakeJudgeBackend(respond, ready=ready)
    with pytest.raises(JudgeUnavailableError):
        classifier_for(tmp_path, backend).classify(messages("!a x", "!b x", "!c x"))
    assert len(backend.requests) == labeling_settings().max_attempts


def test_duplicate_message_ids_are_refused_without_quoting_them(tmp_path: Path) -> None:
    pool = pl.DataFrame({"message_id": ["a", "a", "b"], "text": ["!x y", "hi", "yo"]})
    with pytest.raises(CommandInputError, match="1 repeated") as error:
        classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for())).classify(pool)
    assert "'a'" not in str(error.value)


def test_a_null_text_is_refused_with_a_count(tmp_path: Path) -> None:
    pool = pl.DataFrame(
        {"message_id": ["a", "b"], "text": ["!x y", None]},
        schema={"message_id": pl.String, "text": pl.String},
    )
    with pytest.raises(CommandInputError, match="1 null"):
        classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for())).classify(pool)


def test_a_run_of_invalid_candidates_stops_early_with_counts_only(tmp_path: Path) -> None:
    def broken(request: object) -> str:
        raise JudgeTransientError("503")

    backend = FakeJudgeBackend(broken)
    pool = messages(*[f"!cmd{i} SECRET-MESSAGE-TEXT" for i in range(50)])
    with pytest.raises(InvalidStreakError, match="3 candidates in a row") as error:
        classifier_for(tmp_path, backend, max_consecutive_invalid=3).classify(pool)
    assert "SECRET" not in str(error.value)
    assert len(backend.requests) == 3 * labeling_settings().max_attempts


def test_the_streak_error_tells_the_operator_what_to_do(tmp_path: Path) -> None:
    def refuse(request: object) -> str:
        raise JudgeRejectedError("judge refused the input with status 413")

    pool = messages(*[f"!cmd{i} SECRET-MESSAGE-TEXT" for i in range(5)])
    with pytest.raises(InvalidStreakError) as error:
        classifier_for(tmp_path, FakeJudgeBackend(refuse), max_consecutive_invalid=3).classify(pool)
    text = str(error.value)
    assert "raise labeling.max_consecutive_invalid and labeling.max_invalid_share" in text
    assert "filter" in text
    assert "labeling.max_invalid_share" in text
    assert "raise both" in text
    assert "SECRET" not in text


def refusing_every_other_candidate(request: object) -> str:
    if "odd" in request.user:  # type: ignore[attr-defined]
        raise JudgeRejectedError("judge refused the input with status 400")
    return command_verdict(CommandClass.NOT_COMMAND)


def alternating_pool(count: int) -> pl.DataFrame:
    return messages(*[f"!cmd refuse {'odd' if i % 2 else 'even'}{i}" for i in range(count)])


def test_a_judge_failing_every_other_call_stops_once_the_share_cannot_recover(
    tmp_path: Path,
) -> None:
    backend = FakeJudgeBackend(refusing_every_other_candidate)
    classifier = classifier_for(tmp_path, backend, max_invalid_share=0.2)
    with pytest.raises(InvalidShareError, match=r"3 of 10 candidates.*0\.2") as error:
        classifier.classify(alternating_pool(10))
    assert "odd" not in str(error.value)
    assert len(backend.requests) == 6


def test_the_share_is_over_candidates_only_so_plain_messages_do_not_dilute_it(
    tmp_path: Path,
) -> None:
    backend = FakeJudgeBackend(refusing_every_other_candidate)
    pool = messages("!cmd refuse odd1", *["plain"] * 50)
    with pytest.raises(InvalidShareError, match="1 of 1 candidates"):
        classifier_for(tmp_path, backend, max_invalid_share=0.5).classify(pool)


def test_a_share_exactly_at_the_limit_runs_to_the_end(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(refusing_every_other_candidate)
    flags = classifier_for(tmp_path, backend, max_invalid_share=0.5).classify(alternating_pool(10))
    assert flags["answer_source"].to_list().count("rejected") == 5
    assert len(backend.requests) == 10


def test_a_zero_share_stops_at_the_first_unanswered_candidate(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(refusing_every_other_candidate)
    with pytest.raises(InvalidShareError, match="1 of 10 candidates"):
        classifier_for(tmp_path, backend, max_invalid_share=0.0).classify(alternating_pool(10))
    assert len(backend.requests) == 2


def test_the_judge_usage_is_read_through_the_classifier(tmp_path: Path) -> None:
    classifier = classifier_for(tmp_path, FakeJudgeBackend(answers_command_only_for()))
    classifier.classify(messages("!play one", "!play two"))
    assert classifier.usage.calls_this_run == 2.0


def test_an_answer_resets_the_run_of_invalid_candidates(tmp_path: Path) -> None:
    def respond(request: object) -> str:
        if "bad" in request.user:  # type: ignore[attr-defined]
            raise JudgeRejectedError("judge refused the input with status 400")
        return command_verdict(CommandClass.NOT_COMMAND)

    pool = messages("!bad 1", "!bad 2", "!good", "!bad 3", "!bad 4", "!good 2", "!bad 5")
    flags = classifier_for(tmp_path, FakeJudgeBackend(respond), max_consecutive_invalid=3).classify(
        pool
    )
    assert flags["answer_source"].to_list().count("rejected") == 5


def test_non_candidates_do_not_break_a_run_of_invalid_candidates(tmp_path: Path) -> None:
    def refuse(request: object) -> str:
        raise JudgeRejectedError("judge refused the input with status 400")

    pool = messages("!bad 1", "plain", "!bad 2", "more plain", "!bad 3")
    with pytest.raises(InvalidStreakError):
        classifier_for(tmp_path, FakeJudgeBackend(refuse), max_consecutive_invalid=3).classify(pool)
