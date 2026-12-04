from pathlib import Path

import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    HIT_HARD_NEGATIVES,
    VERDICT_EXAMPLES_FILE_NAME,
    FewShotExample,
    FewShotExamples,
    HitLabel,
    VerdictAnswer,
    VerdictExamplesError,
    derive_hit_examples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def example(rule_id: str, verdict: Verdict, message: str) -> FewShotExample:
    return FewShotExample(
        rule_id=rule_id,
        rule_text=f"<text of {rule_id}>",
        parent=f"<parent of {message}>",
        message=message,
        answer=VerdictAnswer(
            verdict=verdict,
            severity=min(verdict.valid_severities),
            rule_ids=() if verdict is Verdict.V0 else (rule_id,),
            discretion_used=False,
        ),
    )


CALM = example("calm", Verdict.V0, "<calm message>")
QUIET = example("quiet", Verdict.V0, "<quiet message>")
RUDE = example("rude", Verdict.V2, "<rude message>")
SPAM = example("spam", Verdict.V1, "<spam message>")
NEGATIVES = (("rude", "calm"), ("spam", "rude"))


def triples(derived: tuple[object, ...]) -> list[tuple[str, str, HitLabel]]:
    return [(item.message, item.rule_id, item.answer.verdict) for item in derived]  # type: ignore[attr-defined]


def test_each_example_is_yes_under_its_own_rule_and_a_pass_is_no() -> None:
    derived = derive_hit_examples((CALM, QUIET, RUDE), ())
    assert triples(derived) == [
        ("<calm message>", "calm", HitLabel.NO),
        ("<quiet message>", "quiet", HitLabel.NO),
        ("<rude message>", "rude", HitLabel.YES),
    ]


def test_a_hard_negative_follows_its_positive_with_the_message_under_another_rule() -> None:
    derived = derive_hit_examples((CALM, RUDE, SPAM), NEGATIVES)
    assert triples(derived) == [
        ("<calm message>", "calm", HitLabel.NO),
        ("<rude message>", "rude", HitLabel.YES),
        ("<rude message>", "calm", HitLabel.NO),
        ("<spam message>", "spam", HitLabel.YES),
        ("<spam message>", "rude", HitLabel.NO),
    ]


def test_a_hard_negative_keeps_the_parent_of_its_message_and_takes_the_text_of_the_other_rule() -> (
    None
):
    negative = derive_hit_examples((CALM, RUDE, SPAM), NEGATIVES)[2]
    assert negative.parent == "<parent of <rude message>>"
    assert negative.rule_text == "<text of calm>"
    assert negative.answer.verdict is HitLabel.NO


def test_fewer_than_half_no_is_refused() -> None:
    with pytest.raises(VerdictExamplesError, match="at least half"):
        derive_hit_examples((CALM, RUDE, SPAM), ())
    assert derive_hit_examples((CALM, RUDE, SPAM), NEGATIVES)


@pytest.mark.parametrize(
    "negatives",
    [(("rude", "absent"),), (("absent", "calm"),), (("calm", "rude"),), (("rude", "rude"),)],
    ids=["unknown-rule", "unknown-message", "message-of-a-pass", "its-own-rule"],
)
def test_a_hard_negative_that_does_not_fit_the_examples_is_refused(
    negatives: tuple[tuple[str, str], ...],
) -> None:
    with pytest.raises(VerdictExamplesError, match="hard negative"):
        derive_hit_examples((CALM, RUDE), negatives)


def test_the_tracked_examples_give_nine_yes_and_at_least_half_no_with_the_tracked_pairing() -> None:
    loaded = FewShotExamples(REPO_ROOT / "prompts" / VERDICT_EXAMPLES_FILE_NAME).read()
    derived = derive_hit_examples(loaded.examples, HIT_HARD_NEGATIVES)
    answers = [item.answer.verdict for item in derived]
    assert answers.count(HitLabel.YES) == 9
    assert answers.count(HitLabel.NO) >= len(derived) / 2
    assert len(derived) == 9 + 3 + len(HIT_HARD_NEGATIVES)


def test_each_tracked_hard_negative_is_a_message_under_a_rule_other_than_its_own() -> None:
    assert all(message != under for message, under in HIT_HARD_NEGATIVES)
    assert len(set(HIT_HARD_NEGATIVES)) == len(HIT_HARD_NEGATIVES)
