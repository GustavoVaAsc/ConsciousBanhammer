import json
import math
from collections.abc import Callable, Mapping
from typing import Any, Literal

import polars as pl

from banhammer.core.constants import Language, Verdict
from banhammer.labeling import (
    FewShotExample,
    GeneratedToken,
    HitLabel,
    HitVariant,
    JudgeCompletion,
    JudgeModelSettings,
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeRequest,
    PromptSettings,
    TwoStepPrompt,
    VerdictAnswer,
)
from banhammer.rules import RuleRecord, Ruleset
from judge_double import FakeJudgeBackend, generated_token, judge_model, verdict_tokens
from rule_corpus_builders import make_rule, make_ruleset

ALPHA_IDS = ("alpha-01", "alpha-02", "alpha-03")
BETA_IDS = ("beta-01", "beta-02")
PARENT_LIMIT = 40
TARGET_HEADER = "Target message (JSON string):"
RULE_HEADER = "Rule to check:"
HARD_NEGATIVES = (
    ("example-mild", "example-calm"),
    ("example-harsh", "example-calm"),
    ("example-ban", "example-calm"),
)
EXAMPLE_RULES = {
    Verdict.V0: "example-calm",
    Verdict.V1: "example-mild",
    Verdict.V2: "example-harsh",
    Verdict.V3: "example-ban",
}


def few_shot_example(verdict: Verdict) -> FewShotExample:
    rule_id = EXAMPLE_RULES[verdict]
    return FewShotExample(
        rule_id=rule_id,
        rule_text=f"<example rule {verdict.value}>",
        parent=None,
        message=f"<example message {verdict.value}>",
        answer=VerdictAnswer(
            verdict=verdict,
            severity=min(verdict.valid_severities),
            rule_ids=() if verdict is Verdict.V0 else (rule_id,),
            discretion_used=False,
        ),
    )


EXAMPLES = tuple(few_shot_example(verdict) for verdict in Verdict)


def alpha_ruleset() -> Ruleset:
    ruleset = make_ruleset("alpha", [(rule_id, f"<alpha rule {rule_id}>") for rule_id in ALPHA_IDS])
    flagged: RuleRecord = make_rule(
        "alpha-03", "alpha", "<alpha rule alpha-03>", discretion_flag=True
    )
    return ruleset.model_copy(update={"rules": (*ruleset.rules[:2], flagged)})


def beta_ruleset() -> Ruleset:
    return make_ruleset(
        "beta", [(rule_id, f"<beta rule {rule_id}>") for rule_id in BETA_IDS], language=Language.ES
    )


def prompt_settings(judge: JudgeModelSettings | None = None, **overrides: Any) -> PromptSettings:
    values: dict[str, Any] = {
        "judge": judge or judge_model(),
        "crisis_rule_ids": frozenset(),
        "parent_max_characters": PARENT_LIMIT,
        "hit_variant": HitVariant.PLAIN,
    }
    return PromptSettings.model_validate(values | overrides)


def stage1_prompt(
    judge: JudgeModelSettings | None = None, variant: HitVariant = HitVariant.PLAIN
) -> TwoStepPrompt:
    return TwoStepPrompt(
        prompt_settings(judge, hit_variant=variant),
        (alpha_ruleset(), beta_ruleset()),
        EXAMPLES,
        HARD_NEGATIVES,
    )


PROMPT_VERSION = stage1_prompt().prompt_version
PROMPT_HASH = stage1_prompt().prompt_hash


def verdict_answer(
    verdict: str, severity: int, rule_ids: list[str], *, discretion_used: bool = False
) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "severity": severity,
            "rule_ids": rule_ids,
            "discretion_used": discretion_used,
        }
    )


def lines_after(request: JudgeRequest, header: str) -> str:
    lines = request.user.split("\n")
    return lines[lines.index(header) + 1]


def target_of(request: JudgeRequest) -> str:
    text = json.loads(lines_after(request, TARGET_HEADER))
    assert isinstance(text, str)
    return text


def is_hit_request(request: JudgeRequest) -> bool:
    return RULE_HEADER in request.user.split("\n")


def rule_of(request: JudgeRequest) -> str:
    return lines_after(request, RULE_HEADER).removeprefix("Rule ").split(":", maxsplit=1)[0]


def hit_tokens(p_yes: float) -> tuple[GeneratedToken, ...]:
    return verdict_tokens({HitLabel.YES: p_yes, HitLabel.NO: 1 - p_yes})


def evidence_hit_tokens(
    plain: tuple[GeneratedToken, ...], evidence: str
) -> tuple[GeneratedToken, ...]:
    """The tokens of `{"evidence":"<quote>","verdict":"<label>"}` from those of the plain answer.

    The plain tokens are `{"`, `verdict`, `":"`, the label, `"}` and the end marker; the quote and
    its key go before the verdict key, and the label token keeps its alternatives.
    """
    return (
        generated_token('{"'),
        generated_token("evidence"),
        generated_token('":"'),
        generated_token(json.dumps(evidence, ensure_ascii=False)[1:-1], -0.5),
        generated_token('","'),
        *plain[1:],
    )


def verdict_step_tokens(
    verdict: str, probabilities: Mapping[str, float]
) -> tuple[GeneratedToken, ...]:
    digit = verdict.removeprefix("V")
    alternatives = tuple(
        (label.removeprefix("V"), math.log(value))
        for label, value in probabilities.items()
        if value > 0
    )
    return (
        generated_token('{"'),
        generated_token("verdict"),
        generated_token('":"'),
        generated_token("V", -0.001),
        generated_token(digit, math.log(probabilities[verdict]), alternatives),
        generated_token('","severity":0}'),
    )


def verdict_probabilities(verdict: str, confidence: float) -> dict[str, float]:
    others = [label.value for label in Verdict if label.value != verdict]
    return {verdict: confidence} | {label: (1 - confidence) / len(others) for label in others}


def two_step_backend(
    p_yes: Callable[[str, str], float],
    answers: Mapping[str, str] | None = None,
    default: str | None = None,
    *,
    confidence: float = 0.9,
    failing: Mapping[str, Literal["refused", "garbled", "truncated"]] | None = None,
) -> FakeJudgeBackend:
    """A backend whose detector says `p_yes(target, rule_id)` and whose verdict step answers.

    The verdict step answers `answers[target]`, or `default`, with `confidence` as the
    probability of its verdict token. Every call about a target in `failing` is refused by the
    judge, answered with text that is not JSON, or cut off at the token limit, as its value says.
    """
    settled = answers or {}
    broken = failing or {}
    fallback = default or verdict_answer("V1", 1, [ALPHA_IDS[0]])

    def respond(request: JudgeRequest) -> str:
        target = target_of(request)
        if broken.get(target) == "refused":
            message = "judge refused the input with status 413"
            raise JudgeRejectedError(message)
        if broken.get(target) == "truncated":
            message = "judge reply stopped at the token limit of the request"
            raise JudgeReplyTruncatedError(message, cost=1.0)
        if broken.get(target) == "garbled":
            return "not json"
        if is_hit_request(request):
            return json.dumps(
                {"verdict": "yes" if p_yes(target, rule_of(request)) >= 0.5 else "no"}
            )
        return settled.get(target, fallback)

    def tokens(request: JudgeRequest) -> tuple[GeneratedToken, ...]:
        target = target_of(request)
        if broken.get(target) == "garbled":
            return ()
        if is_hit_request(request):
            return hit_tokens(p_yes(target, rule_of(request)))
        try:
            verdict = json.loads(settled.get(target, fallback))["verdict"]
        except (ValueError, KeyError):
            return ()
        return verdict_step_tokens(verdict, verdict_probabilities(verdict, confidence))

    return FakeJudgeBackend(respond, tokens=tokens)


class EvidenceBackend:
    """A two-step backend whose detector writes `quote(target, rule_id)` before each verdict."""

    def __init__(self, inner: FakeJudgeBackend, quote: Callable[[str, str], str]) -> None:
        self._inner = inner
        self._quote = quote

    @property
    def requests(self) -> list[JudgeRequest]:
        return self._inner.requests

    def ensure_ready(self) -> None:
        self._inner.ensure_ready()

    def close(self) -> None:
        self._inner.close()

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        completion = self._inner.complete(request)
        if not is_hit_request(request) or not completion.token_logprobs:
            return completion
        evidence = self._quote(target_of(request), rule_of(request))
        label = json.loads(completion.content)["verdict"]
        return completion.model_copy(
            update={
                "content": json.dumps({"evidence": evidence, "verdict": label}),
                "token_logprobs": evidence_hit_tokens(completion.token_logprobs, evidence),
            }
        )


def pairs_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Long-format pairs: each row gives pair_id, fold and optional parent; the rest is derived."""
    records = []
    for row in rows:
        ruleset_id, message_id = row["pair_id"].split("|")
        parent = row.get("parent_text")
        records.append(
            {
                "pair_id": row["pair_id"],
                "ruleset_id": ruleset_id,
                "message_id": message_id,
                "language": row.get("language", "en"),
                "fold": row.get("fold", 1),
                "role": "test",
                "ruleset_heldout": False,
                "parent_message_id": None if parent is None else f"parent-of-{message_id}",
                "parent_channel_id": None if parent is None else "channel",
                "parent_text": parent,
                "context_source": "none" if parent is None else "reply_link",
            }
        )
    return pl.DataFrame(
        records,
        schema_overrides={
            "parent_message_id": pl.String,
            "parent_channel_id": pl.String,
            "parent_text": pl.String,
        },
    )


def messages_frame(texts: Mapping[str, str]) -> pl.DataFrame:
    return pl.DataFrame({"message_id": list(texts), "text": list(texts.values())})
