import datetime

import pytest

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import DevSource, DevStratum, HitBakeoffInputError, LabelledDraw


def label(pair_id: str, verdict: Verdict | None) -> HumanVerdictLabel:
    violation = verdict not in {None, Verdict.V0}
    return HumanVerdictLabel(
        pair_id=pair_id,
        verdict=verdict,
        severity=None if verdict is None else (1 if violation else 0),
        rule_ids=("alpha-01",) if violation else (),
        discretion_used=False,
        skipped=verdict is None,
        labelled_at=datetime.datetime(2026, 12, 4, tzinfo=datetime.UTC),
        annotator="owner",
    )


DRAW = [
    DevStratum(pair_id="alpha|1", source=DevSource.UNIFORM),
    DevStratum(pair_id="alpha|2", source=DevSource.HIT),
    DevStratum(pair_id="alpha|3", source=DevSource.HIT),
    DevStratum(pair_id="alpha|4", source=DevSource.UNIFORM),
]
LABELS = {
    "alpha|1": label("alpha|1", Verdict.V1),
    "alpha|2": label("alpha|2", Verdict.V0),
    "alpha|3": label("alpha|3", None),
}


def test_the_draw_is_split_into_labelled_skipped_and_unlabelled_pairs() -> None:
    selection = LabelledDraw(DRAW, LABELS)
    assert selection.labelled == ("alpha|1", "alpha|2")
    assert (selection.draw_pairs, selection.skipped_pairs, selection.unlabelled_pairs) == (4, 1, 1)
    assert selection.half_of("alpha|2") is DevSource.HIT


def test_the_owners_verdict_rules_and_violation_of_a_labelled_pair() -> None:
    selection = LabelledDraw(DRAW, LABELS)
    assert selection.verdict_of("alpha|1") is Verdict.V1
    assert selection.rule_ids_of("alpha|1") == ("alpha-01",)
    assert selection.is_violation("alpha|1")
    assert not selection.is_violation("alpha|2")


@pytest.mark.parametrize("pair_id", ["alpha|3", "alpha|4"])
def test_a_skipped_or_unlabelled_pair_has_no_verdict_to_read(pair_id: str) -> None:
    with pytest.raises(HitBakeoffInputError, match="no verdict"):
        LabelledDraw(DRAW, LABELS).verdict_of(pair_id)


def test_a_draw_without_a_single_label_is_refused_with_counts_only() -> None:
    with pytest.raises(HitBakeoffInputError, match=r"no pair of the dev draw.*4 pairs"):
        LabelledDraw(DRAW, {})
