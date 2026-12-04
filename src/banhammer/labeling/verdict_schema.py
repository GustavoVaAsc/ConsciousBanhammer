"""The JSON schema the server decodes the Step-B answer against (D7).

Functional module: a stateless builder of one JSON document from a list of rule ids.

The schema is a choice between one object per verdict. Each object fixes the verdict, admits
only the severities of that verdict on the grid and bounds the citations to the rules given, so
a guided decoder cannot produce a pair off the grid. The properties are written verdict first,
then severity, then the rule ids, then discretion, and a guided decoder writes them in that
order, so the model commits to a verdict before it cites anything. Everything is inline, with
no `$ref`, so the server needs no reference resolution, and no keyword outside what guided
decoding supports, so the distinctness of the ids is left to `VerdictAnswer`.
"""

from collections.abc import Sequence

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import MAX_CITED_RULES, VERDICT_ANSWER_SCHEMA_TITLE

NO_CITATIONS = 0
AT_LEAST_ONE_CITATION = 1


def verdict_response_schema(rule_ids: Sequence[str]) -> dict[str, object]:
    """The schema of an answer that may cite only `rule_ids`, the rules the detector flagged."""
    return {
        "title": VERDICT_ANSWER_SCHEMA_TITLE,
        "type": "object",
        "anyOf": [_branch(verdict, list(rule_ids)) for verdict in Verdict],
    }


def _branch(verdict: Verdict, rule_ids: list[str]) -> dict[str, object]:
    cited = verdict is not Verdict.V0
    properties: dict[str, object] = {
        "verdict": {"const": verdict.value},
        "severity": {"enum": sorted(verdict.valid_severities)},
        "rule_ids": {
            "type": "array",
            "items": {"enum": rule_ids},
            "minItems": AT_LEAST_ONE_CITATION if cited else NO_CITATIONS,
            "maxItems": min(MAX_CITED_RULES, len(rule_ids)) if cited else NO_CITATIONS,
        },
        "discretion_used": {"type": "boolean"},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
