import json
from collections.abc import Callable
from pathlib import Path

from banhammer.labeling import (
    COMMAND_USER_TEMPLATE,
    CommandClass,
    JudgeCompletion,
    JudgeModelSettings,
    JudgeRequest,
    LabelingSettings,
)

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"  # pragma: allowlist secret
PROMPT_VERSION = "test-v1"


def judge_model() -> JudgeModelSettings:
    return JudgeModelSettings(model=MODEL, revision=REVISION)


def labeling_settings(directory: Path | None = None, **overrides: object) -> LabelingSettings:
    root = directory or Path("labeling")
    values: dict[str, object] = {
        "judge_url": "http://127.0.0.1:8000",
        "cache_dir": root / "cache",
        "output_dir": root / "out",
        "timeout": 5.0,
        "max_attempts": 3,
        "retry_delay": 0.0,
        "max_calls": 100,
        "command_prefixes": ("!", ".", "/", "?", "$", "-", "+", "=", ">"),
        "letter_prefix_symbols": ("!",),
        "letter_prefix_max_letters": 3,
        "word_prefixes": ("pls", "owo"),
        "sample_size": 4,
        "max_invalid_share": 0.5,
        "max_consecutive_invalid": 100,
    }
    return LabelingSettings.model_validate(values | overrides)


def request_for(text: str, system: str = "system") -> JudgeRequest:
    return JudgeRequest(
        model=MODEL,
        revision=REVISION,
        prompt_version=PROMPT_VERSION,
        system=system,
        user=COMMAND_USER_TEMPLATE.format(message=json.dumps(text, ensure_ascii=False)),
        response_schema={"type": "object"},
        temperature=0.0,
        max_tokens=32,
    )


def verdict(is_bot_command: bool) -> str:
    return json.dumps({"is_bot_command": is_bot_command})


def command_verdict(command_class: CommandClass) -> str:
    return json.dumps({"command_class": command_class.value})


class FakeJudgeBackend:
    """JudgeBackend double: answers each request through a function, or raises what it raises."""

    def __init__(
        self,
        respond: Callable[[JudgeRequest], str],
        ready: Callable[[], None] | None = None,
        cost: float = 1.0,
    ) -> None:
        self._respond = respond
        self._ready = ready
        self._cost = cost
        self.requests: list[JudgeRequest] = []
        self.readiness_checks = 0
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def ensure_ready(self) -> None:
        self.readiness_checks += 1
        if self._ready is not None:
            self._ready()

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        self.requests.append(request)
        return JudgeCompletion(
            content=self._respond(request),
            prompt_tokens=10,
            completion_tokens=2,
            cost=self._cost,
            seconds=0.01,
        )


def answers_command_only_for(*texts: str) -> Callable[[JudgeRequest], str]:
    quoted = [json.dumps(text, ensure_ascii=False) for text in texts]
    return lambda request: command_verdict(
        CommandClass.COMMAND_ONLY
        if any(item in request.user for item in quoted)
        else CommandClass.NOT_COMMAND
    )
