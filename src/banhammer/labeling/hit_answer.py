"""The answer of the hit detector, Step A of the Stage-1 judge: does the message break this rule.

The answer model validates what the judge sends and `hit_response_schema` is the JSON schema the
server decodes it against. The schema is written out and not derived from the model, so a change
to a docstring never changes the cache key of a request. The evidence variant adds a quote of
the target before the verdict (`EvidenceHitAnswer`, `hit_evidence_response_schema`).
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema

from banhammer.labeling.constants import (
    EVIDENCE_FIELD,
    HIT_ANSWER_SCHEMA_TITLE,
    HIT_EVIDENCE_ANSWER_SCHEMA_TITLE,
    HIT_EVIDENCE_MAX_CHARACTERS,
    VERDICT_FIELD,
    HitLabel,
)


class HitAnswer(BaseModel):
    """The detector's answer for one rule: yes or no, and nothing else.

    The field is named `VERDICT_FIELD`, which `verdict_logprobs` looks for in the generated text,
    so P(yes) is read from the log-probabilities of the answer.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    verdict: Annotated[
        HitLabel, WithJsonSchema({"type": "string", "enum": [member.value for member in HitLabel]})
    ]


class EvidenceHitAnswer(HitAnswer):
    """The detector's answer in the evidence variant: a quote of the target, then yes or no.

    `evidence` is the exact words of the target that break the rule, or an empty string when
    none do. The model is told that a yes needs a non-empty quote; that is the rubric's rule for
    the judge, and the answer model does not enforce it, so the reading of P(yes) stays that of
    the verdict token. The quote is at most `HIT_EVIDENCE_MAX_CHARACTERS` long, which the
    schema also tells the guided decoder. The quote is part of the stored answer, so the call
    cache of this variant holds excerpts of message text.
    """

    evidence: str = Field(max_length=HIT_EVIDENCE_MAX_CHARACTERS)


def hit_response_schema() -> dict[str, object]:
    """The schema of a `HitAnswer`: an object with one field that is `yes` or `no`."""
    return {
        "title": HIT_ANSWER_SCHEMA_TITLE,
        "type": "object",
        "properties": {VERDICT_FIELD: {"enum": [member.value for member in HitLabel]}},
        "required": [VERDICT_FIELD],
        "additionalProperties": False,
    }


def hit_evidence_response_schema() -> dict[str, object]:
    """The schema of an `EvidenceHitAnswer`: the evidence, then a verdict that is `yes` or `no`.

    The properties are written evidence first, and a guided decoder writes them in that order,
    so the model commits to a quote before it decides.
    """
    return {
        "title": HIT_EVIDENCE_ANSWER_SCHEMA_TITLE,
        "type": "object",
        "properties": {
            EVIDENCE_FIELD: {"type": "string", "maxLength": HIT_EVIDENCE_MAX_CHARACTERS},
            VERDICT_FIELD: {"enum": [member.value for member in HitLabel]},
        },
        "required": [EVIDENCE_FIELD, VERDICT_FIELD],
        "additionalProperties": False,
    }
