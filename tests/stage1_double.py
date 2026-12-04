import json
from collections.abc import Mapping
from typing import Any

import polars as pl

from banhammer.core.constants import Language, Verdict
from banhammer.labeling import (
    FewShotExample,
    JudgeModelSettings,
    JudgeRequest,
    VerdictAnswer,
    VerdictPrompt,
)
from banhammer.rules import RuleRecord, Ruleset
from judge_double import FakeJudgeBackend, judge_model
from rule_corpus_builders import make_rule, make_ruleset

ALPHA_IDS = ("alpha-01", "alpha-02", "alpha-03")
BETA_IDS = ("beta-01", "beta-02")
PARENT_LIMIT = 40
EXAMPLES = tuple(
    FewShotExample.model_validate(
        {
            "rule_id": "example-rule",
            "rule_text": f"<example rule {verdict.value}>",
            "parent": None,
            "message": f"<example message {verdict.value}>",
            "answer": VerdictAnswer.model_validate_json(
                json.dumps(
                    {
                        "rule_ids": [] if verdict is Verdict.V0 else ["example-rule"],
                        "verdict": verdict.value,
                        "severity": min(verdict.valid_severities),
                        "confidence": 0.9,
                        "discretion_used": False,
                    }
                )
            ),
        }
    )
    for verdict in Verdict
)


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


def stage1_prompt(judge: JudgeModelSettings | None = None) -> VerdictPrompt:
    return VerdictPrompt(
        judge or judge_model(),
        rulesets=(alpha_ruleset(), beta_ruleset()),
        examples=EXAMPLES,
        crisis_rule_ids=frozenset(),
        parent_max_characters=PARENT_LIMIT,
    )


PROMPT_VERSION = stage1_prompt().prompt_version
PROMPT_HASH = stage1_prompt().prompt_hash


def stage1_answer(
    rule_ids: list[str],
    verdict: str,
    severity: int,
    confidence: float = 0.95,
    *,
    discretion_used: bool = False,
) -> str:
    return json.dumps(
        {
            "rule_ids": rule_ids,
            "verdict": verdict,
            "severity": severity,
            "confidence": confidence,
            "discretion_used": discretion_used,
        }
    )


def target_of(request: JudgeRequest) -> str:
    text = json.loads(request.user.split("\n")[-1])
    assert isinstance(text, str)
    return text


def backend_answering(by_text: Mapping[str, str], default: str) -> FakeJudgeBackend:
    return FakeJudgeBackend(lambda request: by_text.get(target_of(request), default))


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
