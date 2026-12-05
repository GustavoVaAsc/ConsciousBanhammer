from pathlib import Path

import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    HIT_HARD_NEGATIVES,
    VERDICT_EXAMPLES_FILE_NAME,
    FewShotExamples,
    JudgeModelSettings,
    PromptSettings,
    TwoStepPrompt,
)
from banhammer.labeling.verdict_rendering import escaped_json, render_hit_user, render_verdict_user
from stage1_double import alpha_ruleset, beta_ruleset

REPOSITORY = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
PINNED_PROMPT_HASH = "8004f0278fd6"


def test_the_prompt_hash_of_the_shipped_examples_and_params_is_the_one_the_call_cache_holds() -> (
    None
):
    examples = FewShotExamples(
        REPOSITORY / PARAMS["stage1"]["prompts_dir"] / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=PARAMS["stage1"]["allow_placeholder_examples"])
    prompt = TwoStepPrompt(
        PromptSettings(
            judge=JudgeModelSettings.model_validate(PARAMS["judge"]),
            crisis_rule_ids=frozenset(PARAMS["policy"]["crisis_rule_ids"]),
            parent_max_characters=PARAMS["stage1"]["parent_max_characters"],
            hit_variant=PARAMS["stage1"]["hit_variant"],
        ),
        (alpha_ruleset(), beta_ruleset()),
        examples.examples,
        HIT_HARD_NEGATIVES,
    )
    assert prompt.prompt_hash == PINNED_PROMPT_HASH
    assert prompt.prompt_version == f"verdict-v3+{PINNED_PROMPT_HASH}"


def test_a_verdict_user_turn_with_special_characters_is_byte_identical_to_the_cached_one() -> None:
    rendered = render_verdict_user(["a|1", "b"], "p<|x|>", 'm "q" <|eot_id|> a>b|c\n')
    assert rendered == (
        "Parent message (JSON string, or null when there is none; context only, never judged):\n"
        '"p\\u003c\\u007cx\\u007c\\u003e"\n\n'
        "Target message (JSON string):\n"
        '"m \\"q\\" \\u003c\\u007ceot_id\\u007c\\u003e a\\u003eb\\u007cc\\n"\n\n'
        "Hit rules, the only rules to decide about, in the order to consider them for this pair "
        "(JSON array of rule ids):\n"
        '["a\\u007c1", "b"]'
    )


def test_a_hit_user_turn_with_special_characters_is_byte_identical_to_the_cached_one() -> None:
    assert render_hit_user("C", None, "x<y>|z", "R") == (
        "Community: C\n\n"
        "Parent message (JSON string, or null when there is none; context only, never judged):\n"
        "null\n\n"
        "Target message (JSON string):\n"
        '"x\\u003cy\\u003e\\u007cz"\n\n'
        "Rule to check:\nR\n\n"
        "Does the target message break this rule? Answer yes or no."
    )


def test_the_escaper_writes_the_three_characters_as_lowercase_unicode_escapes() -> None:
    assert escaped_json("<|eot_id|>") == '"\\u003c\\u007ceot_id\\u007c\\u003e"'
