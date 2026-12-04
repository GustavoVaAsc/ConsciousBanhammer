from typing import Any

import polars as pl
import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    HitReading,
    ModelAnswer,
    PanelAnswer,
    StepBFailure,
    StepBLabelsSchema,
    VerdictAnswer,
    VerdictResult,
    labels_frame,
    panel_label,
    pass_label,
)
from banhammer.messages import MessageSchemaError, validate_frame
from stepb_double import provenance

HITS = (HitReading(rule_id="alpha-01", p_yes=0.9), HitReading(rule_id="alpha-02", p_yes=0.3))
PROVENANCE = provenance()


def answered(verdict: Verdict, severity: int, *rule_ids: str) -> ModelAnswer:
    result = VerdictResult(
        answer=VerdictAnswer(
            verdict=verdict, severity=severity, rule_ids=rule_ids, discretion_used=False
        ),
        token_probability=0.9,
        from_cache=False,
    )
    return ModelAnswer(result, None)


def failed(reason: StepBFailure) -> ModelAnswer:
    return ModelAnswer(None, reason)


def test_a_pair_with_no_hit_is_a_pass_for_both_models_and_they_agree() -> None:
    label = pass_label("alpha|m1")
    assert (label.verdict, label.severity, label.rule_ids) == (Verdict.V0, 0, ())
    assert (label.second_verdict, label.second_severity, label.second_rule_ids) == (
        Verdict.V0,
        0,
        (),
    )
    assert label.hit_rule_ids == ()
    assert (label.lead_failure, label.second_failure, label.agree) == (None, None, True)


def test_the_final_label_is_the_leads_and_the_second_opinion_sits_beside_it() -> None:
    answer = PanelAnswer(
        lead=answered(Verdict.V1, 1, "alpha-01"), second=answered(Verdict.V2, 3, "alpha-02")
    )
    label = panel_label("alpha|m1", HITS, answer)
    assert (label.verdict, label.severity, label.rule_ids) == (Verdict.V1, 1, ("alpha-01",))
    assert (label.second_verdict, label.second_severity, label.second_rule_ids) == (
        Verdict.V2,
        3,
        ("alpha-02",),
    )
    assert label.hit_rule_ids == ("alpha-01", "alpha-02")
    assert label.agree is False


def test_the_models_agree_when_the_verdict_is_the_same_whatever_the_severity_and_rule() -> None:
    answer = PanelAnswer(
        lead=answered(Verdict.V2, 1, "alpha-01"), second=answered(Verdict.V2, 3, "alpha-02")
    )
    assert panel_label("alpha|m1", HITS, answer).agree is True


def test_a_lead_that_failed_leaves_no_final_label_and_is_never_a_silent_pass() -> None:
    answer = PanelAnswer(
        lead=failed(StepBFailure.REFUSED), second=answered(Verdict.V1, 1, "alpha-01")
    )
    label = panel_label("alpha|m1", HITS, answer)
    assert (label.verdict, label.severity, label.rule_ids) == (None, None, None)
    assert label.lead_failure is StepBFailure.REFUSED
    assert label.second_verdict is Verdict.V1
    assert label.agree is None


def test_a_second_opinion_that_failed_is_marked_and_the_lead_label_stands() -> None:
    answer = PanelAnswer(
        lead=answered(Verdict.V1, 1, "alpha-01"), second=failed(StepBFailure.CITATION_ERROR)
    )
    label = panel_label("alpha|m1", HITS, answer)
    assert label.verdict is Verdict.V1
    assert (label.second_verdict, label.second_failure) == (None, StepBFailure.CITATION_ERROR)
    assert label.agree is None


def test_the_frame_has_one_row_per_label_with_the_provenance_and_passes_the_schema() -> None:
    labels = [
        pass_label("alpha|m1"),
        panel_label(
            "alpha|m2",
            HITS,
            PanelAnswer(
                lead=answered(Verdict.V1, 1, "alpha-01"), second=answered(Verdict.V1, 2, "alpha-02")
            ),
        ),
        panel_label(
            "alpha|m3",
            HITS,
            PanelAnswer(lead=failed(StepBFailure.FAILED), second=failed(StepBFailure.REFUSED)),
        ),
    ]
    frame = validate_frame(StepBLabelsSchema, labels_frame(labels, PROVENANCE))
    assert frame["pair_id"].to_list() == ["alpha|m1", "alpha|m2", "alpha|m3"]
    assert frame["verdict"].to_list() == ["V0", "V1", None]
    assert frame["lead_failure"].to_list() == [None, None, "failed"]
    assert frame["second_failure"].to_list() == [None, None, "refused"]
    assert frame["agree"].to_list() == [True, True, None]
    assert frame["rule_ids"].to_list() == [[], ["alpha-01"], None]
    assert set(frame["lead_model"]) == {PROVENANCE.lead.model}
    assert set(frame["second_revision"]) == {PROVENANCE.second.revision}
    assert set(frame["prompt_version"]) == {PROVENANCE.prompt_version}


def good_row(**overrides: Any) -> pl.DataFrame:
    label = panel_label(
        "alpha|m1",
        HITS,
        PanelAnswer(
            lead=answered(Verdict.V1, 1, "alpha-01"), second=answered(Verdict.V1, 1, "alpha-01")
        ),
    )
    frame = labels_frame([label], PROVENANCE)
    return frame.with_columns(
        [pl.lit(value, dtype=frame.schema[name]).alias(name) for name, value in overrides.items()]
    )


@pytest.mark.parametrize(
    "override",
    [
        {"severity": 3},
        {"verdict": "V0"},
        {"verdict": None},
        {"lead_failure": "refused"},
        {"second_verdict": "V3", "second_severity": 3},
        {"agree": False},
        {"rule_ids": ["alpha-03"]},
        {"hit_rule_ids": []},
        {"lead_failure": "not-a-reason", "verdict": None, "severity": None, "rule_ids": None},
    ],
)
def test_a_frame_that_breaks_a_rule_of_the_labels_is_refused(override: dict[str, Any]) -> None:
    with pytest.raises(MessageSchemaError):
        validate_frame(StepBLabelsSchema, good_row(**override))


def test_the_good_row_of_the_negative_tests_is_valid() -> None:
    validate_frame(StepBLabelsSchema, good_row())
