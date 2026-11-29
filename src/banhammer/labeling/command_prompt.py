"""The prompt and the answer schema of the bot-command question."""

import json

from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import (
    COMMAND_PROMPT_VERSION,
    COMMAND_SYSTEM_PROMPT,
    COMMAND_USER_TEMPLATE,
    JUDGE_TEMPERATURE,
    MAX_COMPLETION_TOKENS,
)
from banhammer.labeling.records import JudgeRequest


class CommandVerdict(BaseModel):
    """The judge's answer: whether the message is a command for a bot.

    One boolean and no free text, so the answer cannot carry anything but the verdict. Strict
    mode accepts a JSON boolean only, not the string `"true"`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    is_bot_command: bool


class CommandPrompt:
    """Builds the judge request for one message.

    The rules are in the system turn and the message is alone in the user turn, as a JSON
    string: quotes and line breaks inside it are escaped, so the text cannot end its own
    quotation and pass itself off as instructions. Whatever the text says, the answer must still
    fit the one-boolean schema, which the server enforces while decoding.
    """

    def __init__(self, model: str, revision: str) -> None:
        """Take the model that is asked and its commit, both part of every cache key."""
        self._model = model
        self._revision = revision
        self._schema = CommandVerdict.model_json_schema()

    def request(self, text: str) -> JudgeRequest:
        """The request that asks whether `text` is a bot command."""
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
