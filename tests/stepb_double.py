from pathlib import Path
from typing import Literal

import polars as pl

from banhammer.labeling import (
    Budget,
    CallCache,
    HostedModelSettings,
    JudgeBackend,
    JudgeClient,
    OrderedWorkers,
    ShuffleSeeder,
    Stage1Hits,
    Stage1Identity,
    StepBLabellingProvenance,
    StepBPanel,
    VerdictStep,
)
from judge_double import FakeJudgeBackend
from openrouter_double import hosted_model, openrouter_settings
from stage1_double import stage1_prompt, two_step_backend

LEAD_MODEL = hosted_model(model="google/gemma-4-31b-it")
SECOND_MODEL = hosted_model(
    model="qwen/qwen4-35b-a3b", provider="akashml/fp8", provider_name="AkashML"
)
SEEDER = ShuffleSeeder(5)
Failing = dict[str, Literal["refused", "garbled", "truncated"]]


def answering(answer: str, failing: Failing | None = None) -> FakeJudgeBackend:
    return two_step_backend(lambda *_: 0.9, default=answer, failing=failing)


def panel_for(
    tmp_path: Path,
    lead: JudgeBackend,
    second: JudgeBackend,
    budget: Budget | None = None,
    concurrency: int = 1,
) -> tuple[StepBPanel, CallCache]:
    cache = CallCache(tmp_path / "ledger.jsonl")
    shared = budget or Budget(30.0, cache.total_cost(), 0.05, unit="USD")
    settings = openrouter_settings()

    def step(backend: JudgeBackend, model: HostedModelSettings) -> VerdictStep:
        prompt = stage1_prompt(model)
        return VerdictStep(JudgeClient(backend, cache, shared, settings), prompt.verdict)

    panel = StepBPanel(
        step(lead, LEAD_MODEL),
        step(second, SECOND_MODEL),
        SEEDER,
        shared,
        OrderedWorkers(concurrency),
    )
    return panel, cache


STAGE1_IDENTITY = Stage1Identity(
    prompt_hash="0123456789ab", model="step-a-judge", revision="r" * 40, hit_threshold=0.1
)
HIT_RULES_TYPE = pl.List(pl.Struct({"rule_id": pl.String, "p_yes": pl.Float64}))


def provenance(pair_limit: int | None = None) -> StepBLabellingProvenance:
    return StepBLabellingProvenance(
        lead=LEAD_MODEL,
        second=SECOND_MODEL,
        step_a_model=STAGE1_IDENTITY.model,
        step_a_revision=STAGE1_IDENTITY.revision,
        prompt_version="verdict-v3+0123456789ab",
        prompt_hash=STAGE1_IDENTITY.prompt_hash,
        examples_are_placeholders=False,
        pair_limit=pair_limit,
    )


def stage1_hits(hits: dict[str, list[str] | None]) -> Stage1Hits:
    """The Stage-1 labels of the pairs: the hit rules of each (p_yes 0.9), None when unanswered."""
    rows = [
        {
            "pair_id": pair_id,
            "hit_rules": None
            if rules is None
            else [{"rule_id": rule_id, "p_yes": 0.9} for rule_id in rules],
            "prompt_hash": STAGE1_IDENTITY.prompt_hash,
            "model": STAGE1_IDENTITY.model,
            "revision": STAGE1_IDENTITY.revision,
        }
        for pair_id, rules in hits.items()
    ]
    frame = pl.DataFrame(rows, schema_overrides={"hit_rules": HIT_RULES_TYPE})
    return Stage1Hits(frame, STAGE1_IDENTITY, STAGE1_IDENTITY)


def items_frame(texts: dict[str, str]) -> pl.DataFrame:
    """The unique pairs of ruleset alpha with their text, one row per pair id."""
    return pl.DataFrame(
        {
            "pair_id": list(texts),
            "ruleset_id": ["alpha"] * len(texts),
            "parent_text": [None] * len(texts),
            "text": list(texts.values()),
        },
        schema_overrides={"parent_text": pl.String},
    )
