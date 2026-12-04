"""The answer of the hit detector, Step A of the Stage-1 judge: does the message break this rule.

The answer model validates what the judge sends and `hit_response_schema` is the JSON schema the
server decodes it against. The schema is written out and not derived from the model, so a change
to a docstring never changes the cache key of a request.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, WithJsonSchema

from banhammer.labeling.constants import HIT_ANSWER_SCHEMA_TITLE, VERDICT_FIELD, HitLabel


class HitAnswer(BaseModel):
    """The detector's answer for one rule: yes or no, and nothing else.

    The field is named `VERDICT_FIELD`, which `verdict_logprobs` looks for in the generated text,
    so P(yes) is read from the log-probabilities of the answer.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    verdict: Annotated[
        HitLabel, WithJsonSchema({"type": "string", "enum": [member.value for member in HitLabel]})
    ]


def hit_response_schema() -> dict[str, object]:
    """The schema of a `HitAnswer`: an object with one field that is `yes` or `no`."""
    return {
        "title": HIT_ANSWER_SCHEMA_TITLE,
        "type": "object",
        "properties": {VERDICT_FIELD: {"enum": [member.value for member in HitLabel]}},
        "required": [VERDICT_FIELD],
        "additionalProperties": False,
    }
