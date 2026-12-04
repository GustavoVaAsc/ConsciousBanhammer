"""The prompt and the answer schema of the bot-command question."""

import json
from typing import Annotated

from pydantic import BaseModel, ConfigDict, WithJsonSchema

from banhammer.labeling.constants import (
    COMMAND_PROMPT_VERSION,
    COMMAND_SYSTEM_PROMPT,
    COMMAND_USER_TEMPLATE,
    JUDGE_TEMPERATURE,
    MAX_COMPLETION_TOKENS,
    CommandClass,
)
from banhammer.labeling.records import JudgeRequest


class CommandVerdict(BaseModel):
    """The judge's answer: which of the three classes the message belongs to.

    One member of `CommandClass` and no free text, so the answer cannot carry anything but the
    verdict. The schema lists the values inline, with no `$ref`, so the server's guided
    decoding needs no reference resolution. Strict mode accepts one of the exact strings only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    command_class: Annotated[
        CommandClass,
        WithJsonSchema({"type": "string", "enum": [member.value for member in CommandClass]}),
    ]


class CommandPrompt:
    """Builds the judge request for one message.

    The rules are in the system turn and the message is alone in the user turn, as a JSON
    string: quotes and line breaks inside it are escaped, so the text cannot end its own
    quotation or add a line of the template. It is not protected against chat-template special
    tokens such as `<|im_end|>`, which reach the model as they are, so a crafted message can still
    try to pass itself off as instructions (see Known limitations in the labeling README). The
    answer must still fit the one-class schema, which the server enforces while decoding.
    """

    def __init__(self, model: str, revision: str) -> None:
        """Take the model that is asked and its commit, both part of every cache key."""
        self._model = model
        self._revision = revision
        self._schema = CommandVerdict.model_json_schema()

    def request(self, text: str) -> JudgeRequest:
        """The request that asks which class `text` belongs to."""
        return JudgeRequest(
            model=self._model,
            revision=self._revision,
            prompt_version=COMMAND_PROMPT_VERSION,
            system=COMMAND_SYSTEM_PROMPT,
            user=COMMAND_USER_TEMPLATE.format(message=json.dumps(text, ensure_ascii=False)),
            response_schema=self._schema,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=MAX_COMPLETION_TOKENS,
        )
