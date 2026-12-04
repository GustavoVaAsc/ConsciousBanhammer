"""The prompt and the answer schema of the question whether two rules state the same norm."""

import json
from typing import Annotated

from pydantic import BaseModel, ConfigDict, WithJsonSchema

from banhammer.labeling.constants import (
    JUDGE_TEMPERATURE,
    MAX_COMPLETION_TOKENS,
    RULE_PAIR_PROMPT_VERSION,
    RULE_PAIR_SYSTEM_PROMPT,
    RULE_PAIR_USER_TEMPLATE,
    VERDICT_TOP_LOGPROBS,
    RulePairLabel,
)
from banhammer.labeling.records import JudgeRequest


class RulePairVerdict(BaseModel):
    """The judge's answer: how the second rule stands to the first, and nothing else.

    One member of `RulePairLabel` and no free text. The schema lists the values inline, with no
    `$ref`, so the server's guided decoding needs no reference resolution. The field is named
    `VERDICT_FIELD`, which `verdict_logprobs` looks for in the generated text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    verdict: Annotated[
        RulePairLabel,
        WithJsonSchema({"type": "string", "enum": [member.value for member in RulePairLabel]}),
    ]


class RulePairPrompt:
    """Builds the judge request for two rules.

    The rubric is in the system turn and the two rules are in the user turn, each as a JSON
    string, so a rule cannot end its own quotation or add a line of the template. Chat-template
    special tokens are not escaped (see Known limitations in the labeling README); the risk is
    small here, because only curated rule text is ever sent and no message of the pool. The
    request asks for the logprobs of the answer, which give P(same) (`RulePairScorer`).
    """

    def __init__(self, model: str, revision: str) -> None:
        """Take the model that is asked and its commit, both part of every cache key."""
        self._model = model
        self._revision = revision
        self._schema = RulePairVerdict.model_json_schema()

    def request(self, first: str, second: str) -> JudgeRequest:
        """The request that asks how `second` stands to `first`; swapping them swaps the answer."""
        return JudgeRequest(
            model=self._model,
            revision=self._revision,
            prompt_version=RULE_PAIR_PROMPT_VERSION,
            system=RULE_PAIR_SYSTEM_PROMPT,
            user=RULE_PAIR_USER_TEMPLATE.format(
                first=json.dumps(first, ensure_ascii=False),
                second=json.dumps(second, ensure_ascii=False),
            ),
            response_schema=self._schema,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=MAX_COMPLETION_TOKENS,
            top_logprobs=VERDICT_TOP_LOGPROBS,
        )
