import math

import pytest
from pydantic import ValidationError

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    GeneratedToken,
    HitLabel,
    RulePairLabel,
    VerdictLogprobError,
    read_label_logprobs,
)
from judge_double import generated_token, verdict_tokens


def token(text: str, *alternatives: tuple[str, float]) -> GeneratedToken:
    return generated_token(text, dict(alternatives).get(text, 0.0), alternatives)


def test_the_probabilities_are_the_label_tokens_normalised_among_themselves() -> None:
    tokens = verdict_tokens(
        {
            RulePairLabel.SAME: 0.6,
            RulePairLabel.NARROWER: 0.2,
            RulePairLabel.DIFFERENT: 0.1,
        }
    )
    probabilities = read_label_logprobs(tokens, RulePairLabel).probabilities
    assert probabilities[RulePairLabel.SAME] == pytest.approx(0.6 / 0.9)
    assert probabilities[RulePairLabel.NARROWER] == pytest.approx(0.2 / 0.9)
    assert probabilities[RulePairLabel.BROADER] == 0.0
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_a_token_that_starts_no_label_carries_no_mass() -> None:
    tokens = (
        token('{"verdict":"'),
        token("same", ("same", math.log(0.02)), ("The", math.log(0.9)), ("x", math.log(0.05))),
        token('"}'),
    )
    assert read_label_logprobs(tokens, RulePairLabel).probabilities[RulePairLabel.SAME] == 1.0


def test_the_chosen_token_counts_once_when_it_is_also_in_the_alternatives() -> None:
    tokens = (
        token('{"verdict":"'),
        generated_token(
            "same", math.log(0.5), (("same", math.log(0.5)), ("different", math.log(0.5)))
        ),
    )
    assert read_label_logprobs(tokens, RulePairLabel).probabilities[
        RulePairLabel.SAME
    ] == pytest.approx(0.5)


def test_a_token_that_carries_the_quote_before_the_label_is_read_from_the_label_on() -> None:
    tokens = (
        token('{"verdict":'),
        token(' "same', (' "same', math.log(0.3)), (' "diff', math.log(0.1)), (" nope", -0.1)),
        token('"}'),
    )
    probabilities = read_label_logprobs(tokens, RulePairLabel).probabilities
    assert probabilities[RulePairLabel.SAME] == pytest.approx(0.75)
    assert probabilities[RulePairLabel.DIFFERENT] == pytest.approx(0.25)


def test_a_token_that_carries_the_closing_quote_and_brace_still_names_its_label() -> None:
    tokens = (
        token('{"verdict": "'),
        token('same"}', ('same"}', math.log(0.4)), ('different"}', math.log(0.4))),
    )
    assert read_label_logprobs(tokens, RulePairLabel).probabilities[
        RulePairLabel.SAME
    ] == pytest.approx(0.5)


def test_a_token_that_is_only_the_first_letter_of_a_label_counts_for_that_label() -> None:
    tokens = (
        token('{"verdict":"'),
        token("s", ("s", math.log(0.2)), ("d", math.log(0.2)), ("n", math.log(0.2))),
    )
    probabilities = read_label_logprobs(tokens, RulePairLabel).probabilities
    assert probabilities[RulePairLabel.SAME] == pytest.approx(1 / 3)
    assert probabilities[RulePairLabel.NARROWER] == pytest.approx(1 / 3)


def test_the_labels_start_with_different_letters_so_a_partial_token_names_one_label() -> None:
    initials = [label.value[0] for label in RulePairLabel]
    assert len(set(initials)) == len(initials)


@pytest.mark.parametrize(
    "tokens",
    [
        (),
        (token('{"other":"'), token("same", ("same", -0.1))),
        (token('{"verdict":"'),),
        (token('{"verdict":"'), token("The", ("The", -0.1), ("Hello", -2.0))),
    ],
    ids=["no-tokens", "no-verdict-field", "ends-before-value", "no-label-alternative"],
)
def test_an_answer_without_usable_logprobs_is_an_error(tokens: tuple[GeneratedToken, ...]) -> None:
    with pytest.raises(VerdictLogprobError):
        read_label_logprobs(tokens, RulePairLabel)


def test_the_chosen_label_is_the_one_the_generated_token_starts() -> None:
    tokens = verdict_tokens({RulePairLabel.NARROWER: 0.7, RulePairLabel.SAME: 0.3})
    assert read_label_logprobs(tokens, RulePairLabel).chosen is RulePairLabel.NARROWER


def test_a_generated_token_that_starts_no_label_has_no_chosen_label() -> None:
    tokens = (
        token('{"verdict":"'),
        generated_token("zzz", -0.1, (("same", math.log(0.5)), ("different", math.log(0.5)))),
    )
    reading = read_label_logprobs(tokens, RulePairLabel)
    assert reading.chosen is None
    assert reading.probabilities[RulePairLabel.SAME] == pytest.approx(0.5)


def test_a_logprob_above_zero_is_refused_before_it_can_overflow_an_exponential() -> None:
    with pytest.raises(ValidationError):
        generated_token("same", 1000.0)
    with pytest.raises(ValidationError):
        generated_token("same", -0.1, (("same", 800.0),))


def test_the_server_floor_for_an_impossible_token_is_zero_mass_and_no_underflow_error() -> None:
    tokens = (
        token('{"verdict":"'),
        generated_token(
            "same", -0.01, (("same", -0.01), ("different", -9999.0), ("narrower", -1e30))
        ),
    )
    probabilities = read_label_logprobs(tokens, RulePairLabel).probabilities
    assert probabilities[RulePairLabel.SAME] == 1.0
    assert probabilities[RulePairLabel.DIFFERENT] == 0.0


def test_labels_that_all_underflow_are_an_error_not_a_division_by_zero() -> None:
    tokens = (
        token('{"verdict":"'),
        generated_token("same", -9999.0, (("same", -9999.0), ("different", -9999.0))),
    )
    with pytest.raises(VerdictLogprobError):
        read_label_logprobs(tokens, RulePairLabel)


def test_a_label_that_shares_its_first_letter_is_read_at_the_token_that_tells_them_apart() -> None:
    tokens = (
        token('{"verdict": "'),
        token("V", ("V", -0.01)),
        token("2", ("1", math.log(0.1)), ("2", math.log(0.6)), ("3", math.log(0.3)), ("x", -0.1)),
        token('",'),
    )
    reading = read_label_logprobs(tokens, Verdict)
    assert reading.chosen is Verdict.V2
    assert reading.probabilities[Verdict.V2] == pytest.approx(0.6)
    assert reading.probabilities[Verdict.V1] == pytest.approx(0.1)
    assert reading.probabilities[Verdict.V0] == 0.0
    assert sum(reading.probabilities.values()) == pytest.approx(1.0)


def test_a_whole_label_token_is_read_at_its_own_position_among_the_other_whole_labels() -> None:
    tokens = (
        token('{"verdict": "'),
        token("V1", ("V1", math.log(0.75)), ("V0", math.log(0.25)), ("V", -0.01)),
    )
    reading = read_label_logprobs(tokens, Verdict)
    assert reading.chosen is Verdict.V1
    assert reading.probabilities[Verdict.V1] == pytest.approx(0.75)


def test_a_label_that_is_still_ambiguous_when_the_tokens_end_is_an_error() -> None:
    tokens = (token('{"verdict": "'), token("V", ("V", -0.01)), token('"}'))
    with pytest.raises(VerdictLogprobError):
        read_label_logprobs(tokens, Verdict)


def test_the_second_token_of_a_label_that_starts_no_label_has_no_chosen_label() -> None:
    tokens = (
        token('{"verdict": "'),
        token("V", ("V", -0.01)),
        generated_token("9", -0.1, (("1", math.log(0.5)), ("2", math.log(0.5)))),
    )
    reading = read_label_logprobs(tokens, Verdict)
    assert reading.chosen is None
    assert reading.probabilities[Verdict.V1] == pytest.approx(0.5)


def test_yes_and_no_differ_in_their_first_letter() -> None:
    tokens = (
        token('{"verdict": "'),
        token("no", ("no", math.log(0.7)), ("yes", math.log(0.3)), ("Yes", math.log(0.2))),
    )
    reading = read_label_logprobs(tokens, HitLabel)
    assert reading.chosen is HitLabel.NO
    assert reading.probabilities[HitLabel.YES] == pytest.approx(0.3)
