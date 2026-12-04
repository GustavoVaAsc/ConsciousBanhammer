import json
import math
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path

from banhammer.labeling import (
    COMMAND_USER_TEMPLATE,
    CommandClass,
    GeneratedToken,
    JudgeCompletion,
    JudgeModelSettings,
    JudgeRequest,
    LabelingSettings,
    RulePairLabel,
)

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"  # pragma: allowlist secret
PROMPT_VERSION = "test-v1"
END_OF_TURN_MARKER = "<|im_end|>"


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
        tokens: Callable[[JudgeRequest], tuple[GeneratedToken, ...]] | None = None,
    ) -> None:
        self._respond = respond
        self._ready = ready
        self._cost = cost
        self._tokens = tokens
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
            token_logprobs=self._tokens(request) if self._tokens else (),
        )


def answers_command_only_for(*texts: str) -> Callable[[JudgeRequest], str]:
    quoted = [json.dumps(text, ensure_ascii=False) for text in texts]
    return lambda request: command_verdict(
        CommandClass.COMMAND_ONLY
        if any(item in request.user for item in quoted)
        else CommandClass.NOT_COMMAND
    )


def generated_token(
    text: str, logprob: float = 0.0, alternatives: tuple[tuple[str, float], ...] = ()
) -> GeneratedToken:
    return GeneratedToken.model_validate(
        {
            "token": text,
            "logprob": logprob,
            "top": [{"token": name, "logprob": value} for name, value in alternatives],
        }
    )


def verdict_tokens(probabilities: Mapping[StrEnum, float]) -> tuple[GeneratedToken, ...]:
    """The tokens of `{"verdict":"<label>"}` where the label token has these alternatives."""
    best = max(probabilities, key=lambda label: probabilities[label])
    alternatives = (
        *((label.value, math.log(value)) for label, value in probabilities.items() if value > 0),
        ("The", -0.1),
    )
    return (
        generated_token('{"'),
        generated_token("verdict"),
        generated_token('":"'),
        generated_token(best.value, math.log(probabilities[best]), alternatives),
        generated_token('"}'),
        generated_token(END_OF_TURN_MARKER),
    )


def rules_asked(request: JudgeRequest) -> tuple[str, str]:
    """The two rule texts of a rule-pair request, in the order they were shown."""
    lines = request.user.split("\n")
    return json.loads(lines[1]), json.loads(lines[4])


def rule_pair_backend(p_same: Callable[[str, str], float]) -> FakeJudgeBackend:
    """A backend that answers `same` with the probability `p_same(first, second)` of the order."""

    def probability(request: JudgeRequest) -> float:
        return p_same(*rules_asked(request))

    def respond(request: JudgeRequest) -> str:
        label = RulePairLabel.SAME if probability(request) >= 0.5 else RulePairLabel.DIFFERENT
        return json.dumps({"verdict": label.value})

    def tokens(request: JudgeRequest) -> tuple[GeneratedToken, ...]:
        same = probability(request)
        return verdict_tokens({RulePairLabel.SAME: same, RulePairLabel.DIFFERENT: 1 - same})

    return FakeJudgeBackend(respond, tokens=tokens)
