import os
from pathlib import Path

import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    API_KEY_VARIABLE,
    JUDGE_SECTION,
    LABELING_SECTION,
    SMALL_JUDGE_SECTION,
    Budget,
    CallCache,
    Combination,
    CommandClass,
    CommandPrompt,
    CommandVerdict,
    HitVariant,
    JudgeCallSettings,
    JudgeClient,
    JudgeModelSettings,
    LabelingSettings,
    PromptSettings,
    RulePairPrompt,
    RulePairScorer,
    ShuffleSeeder,
    Stage1CallSettings,
    TwoStepJudge,
    TwoStepPrompt,
    VerdictItem,
    VllmJudgeBackend,
)
from stage1_double import EXAMPLES, HARD_NEGATIVES, alpha_ruleset, beta_ruleset

REPO_ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER_PAIRS = (
    ("alpha|1", "<placeholder message one>", None),
    ("alpha|2", "<placeholder message two>", "<placeholder parent two>"),
    ("alpha|3", "<placeholder message three>", None),
    ("beta|4", "<placeholder message four>", "<placeholder parent four>"),
    ("beta|5", "<placeholder message five>", None),
)


@pytest.mark.integration
def test_the_local_judge_answers_the_command_question_in_the_schema(tmp_path: Path) -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    settings = LabelingSettings.model_validate(document[LABELING_SECTION])
    judge_model = JudgeModelSettings.model_validate(document[SMALL_JUDGE_SECTION])
    backend = VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), judge_model)
    cache = CallCache(tmp_path / "calls.jsonl")
    client = JudgeClient(backend, cache, Budget(10), settings)
    prompt = CommandPrompt(judge_model.model, judge_model.revision)
    command = client.ask(prompt.request("-p despacito"), CommandVerdict)
    with_content = client.ask(prompt.request(".t buenos dias a todos"), CommandVerdict)
    speech = client.ask(prompt.request("?que hora es en madrid"), CommandVerdict)
    assert command.parsed.command_class is CommandClass.COMMAND_ONLY
    assert with_content.parsed.command_class is CommandClass.COMMAND_WITH_CONTENT
    assert speech.parsed.command_class is CommandClass.NOT_COMMAND
    backend.close()


@pytest.mark.integration
def test_the_local_judge_returns_logprobs_that_rank_a_paraphrase_above_a_different_rule(
    tmp_path: Path,
) -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    settings = JudgeCallSettings.model_validate(document[LABELING_SECTION])
    judge_model = JudgeModelSettings.model_validate(document[SMALL_JUDGE_SECTION])
    backend = VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), judge_model)
    client = JudgeClient(backend, CallCache(tmp_path / "calls.jsonl"), Budget(10), settings)
    scorer = RulePairScorer(client, RulePairPrompt(judge_model.model, judge_model.revision))
    paraphrase = scorer.score("No insults.", "Insulting other members is not allowed.")
    unrelated = scorer.score("No insults.", "Do not post advertisements.")
    narrower = scorer.score("No insults.", "No insults toward moderators.")
    backend.close()
    assert paraphrase.p_same(Combination.MIN) > unrelated.p_same(Combination.MIN)
    assert paraphrase.p_same(Combination.MIN) > narrower.p_same(Combination.MIN)
    assert 0.0 <= unrelated.p_same(Combination.MEAN) <= 1.0


@pytest.mark.integration
def test_the_local_judge_answers_five_placeholder_pairs_in_the_verdict_schema(
    tmp_path: Path,
) -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    settings = Stage1CallSettings.model_validate(document[LABELING_SECTION])
    judge_model = JudgeModelSettings.model_validate(document[JUDGE_SECTION])
    prompt = TwoStepPrompt(
        PromptSettings(
            judge=judge_model,
            crisis_rule_ids=frozenset(),
            parent_max_characters=document["stage1"]["parent_max_characters"],
            hit_variant=HitVariant.PLAIN,
        ),
        (alpha_ruleset(), beta_ruleset()),
        EXAMPLES,
        HARD_NEGATIVES,
    )
    backend = VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), judge_model)
    client = JudgeClient(backend, CallCache(tmp_path / "calls.jsonl"), Budget(100), settings)
    judge = TwoStepJudge(
        client,
        prompt,
        ShuffleSeeder(document["core"]["seed"]),
        document["stage1"]["hit_threshold"],
        document["stage1"]["concurrency"],
    )
    try:
        for pair_id, message, parent in PLACEHOLDER_PAIRS:
            ruleset_id = pair_id.split("|", maxsplit=1)[0]
            item = VerdictItem(
                pair_id=pair_id, ruleset_id=ruleset_id, parent=parent, message=message
            )
            outcome = judge.judge(item)
            assert outcome.answer is not None
            assert outcome.answer.verdict.valid_severities >= {outcome.answer.severity}
            assert 0.0 <= outcome.confidence <= 1.0
    finally:
        backend.close()
