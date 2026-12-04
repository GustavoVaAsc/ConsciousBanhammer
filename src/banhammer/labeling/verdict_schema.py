"""The JSON schema the server decodes the Stage-1 answer against (D7).

Functional module: a stateless builder of one JSON document from a list of rule ids.

The schema is a choice between one object per verdict. Each object fixes the verdict, admits
only the severities of that verdict on the grid and bounds the citations, so a guided decoder
cannot produce a pair off the grid. Everything is inline, with no `$ref`, so the server needs
no reference resolution, and no keyword outside what guided decoding supports, so the
distinctness of the ids is left to `VerdictAnswer`.
"""

from collections.abc import Sequence

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import (
    CONFIDENCE_MAX,
    CONFIDENCE_MIN,
    MAX_CITED_RULES,
    VERDICT_ANSWER_SCHEMA_TITLE,
)

NO_CITATIONS = 0
AT_LEAST_ONE_CITATION = 1


def verdict_response_schema(rule_ids: Sequence[str]) -> dict[str, object]:
    """The schema of an answer under the ruleset whose rules have `rule_ids`."""
    return {
        "title": VERDICT_ANSWER_SCHEMA_TITLE,
        "type": "object",
        "anyOf": [_branch(verdict, list(rule_ids)) for verdict in Verdict],
    }


def _branch(verdict: Verdict, rule_ids: list[str]) -> dict[str, object]:
    cited = verdict is not Verdict.V0
    properties: dict[str, object] = {
        "rule_ids": {
            "type": "array",
            "items": {"enum": rule_ids},
            "minItems": AT_LEAST_ONE_CITATION if cited else NO_CITATIONS,
            "maxItems": MAX_CITED_RULES if cited else NO_CITATIONS,
        },
        "verdict": {"const": verdict.value},
        "severity": {"enum": sorted(verdict.valid_severities)},
        "confidence": {"type": "number", "minimum": CONFIDENCE_MIN, "maximum": CONFIDENCE_MAX},
        "discretion_used": {"type": "boolean"},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
