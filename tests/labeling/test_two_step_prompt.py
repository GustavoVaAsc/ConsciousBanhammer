import re

import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    HIT_EVIDENCE_RUBRIC,
    HIT_RUBRIC,
    VERDICT_PROMPT_VERSION,
    VERDICT_RUBRIC,
    HitPrompt,
    HitVariant,
    TwoStepPrompt,
    VerdictItem,
    VerdictPrompt,
    VerdictPromptError,
    two_step_prompt,
)
from banhammer.labeling.verdict_rendering import DISCRETION_NOTE
from stage1_double import (
    EXAMPLES,
    HARD_NEGATIVES,
    alpha_ruleset,
    beta_ruleset,
    few_shot_example,
    prompt_settings,
)

ITEM = VerdictItem(pair_id="alpha|m1", ruleset_id="alpha", parent=None, message="<target>")


def built(
    examples: tuple = EXAMPLES,  # type: ignore[type-arg]
    negatives: tuple[tuple[str, str], ...] = HARD_NEGATIVES,
    rulesets: tuple = (alpha_ruleset(), beta_ruleset()),  # type: ignore[type-arg]
    **settings: object,
) -> TwoStepPrompt:
    return TwoStepPrompt(prompt_settings(**settings), rulesets, examples, negatives)


def test_the_version_is_the_name_and_a_twelve_character_hash_of_the_content() -> None:
    prompt = built()
    assert VERDICT_PROMPT_VERSION == "verdict-v3"
    assert re.fullmatch(r"[0-9a-f]{12}", prompt.prompt_hash)
    assert prompt.prompt_version == f"verdict-v3+{prompt.prompt_hash}"
    assert built().prompt_hash == prompt.prompt_hash


def test_both_steps_carry_the_one_version_and_the_one_budget_key_that_comes_with_it() -> None:
    prompt = built()
    assert isinstance(prompt.hit, HitPrompt)
    assert isinstance(prompt.verdict, VerdictPrompt)
    hit = prompt.hit.request(ITEM, "alpha-01")
    verdict = prompt.verdict.request(ITEM, ["alpha-01"], 3)
    assert hit.prompt_version == verdict.prompt_version == prompt.prompt_version


def test_a_change_of_a_verdict_example_gets_a_new_hash() -> None:
    changed = (EXAMPLES[0], EXAMPLES[1].model_copy(update={"message": "<another>"}), *EXAMPLES[2:])
    assert built(changed).prompt_hash != built().prompt_hash


def test_a_change_of_the_hard_negatives_gets_a_new_hash_because_the_hit_examples_change() -> None:
    fewer = HARD_NEGATIVES[:2]
    assert built(negatives=fewer).prompt_hash != built().prompt_hash


def test_the_hit_examples_are_derived_from_the_verdict_examples_and_enter_the_hash() -> None:
    swapped = (*EXAMPLES[:3], few_shot_example(Verdict.V3).model_copy(update={"parent": "<p>"}))
    assert built(swapped).prompt_hash != built().prompt_hash


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HIT_RUBRIC", HIT_RUBRIC + " One more rule."),
        ("VERDICT_RUBRIC", VERDICT_RUBRIC + " One more rule."),
        ("HIT_SYSTEM_TEMPLATE", "{rubric}\n{examples}"),
        ("HIT_USER_TEMPLATE", "{community}{parent}{message}{rule}"),
        ("HIT_EVIDENCE_RUBRIC", HIT_EVIDENCE_RUBRIC + " One more rule."),
        ("HIT_EVIDENCE_USER_TEMPLATE", "{community}{parent}{message}{rule}"),
        ("HIT_EVIDENCE_MAX_COMPLETION_TOKENS", 99),
        ("SINGLE_SUBJECT_LABEL", "only about"),
        ("HIT_EXAMPLES_HEADER", "Examples:"),
        ("VERDICT_SYSTEM_TEMPLATE", "{rubric}\n{examples}\n{ruleset}"),
        ("VERDICT_USER_TEMPLATE", "{parent}{message}{order}"),
        ("VERDICT_EXAMPLES_HEADER", "Examples:"),
        ("VERDICT_RULESET_HEADER", "Ruleset:"),
        ("DISCRETION_NOTE", "  Use discretion."),
        ("CRISIS_NOTE", "  Crisis."),
        ("JUDGE_TEMPERATURE", 0.7),
        ("VERDICT_MAX_COMPLETION_TOKENS", 999),
        ("MAX_COMPLETION_TOKENS", 999),
        ("VERDICT_TOP_LOGPROBS", 5),
        ("MAX_CITED_RULES", 2),
        ("VERDICT_SCHEMA_VERSION", 3),
    ],
)
def test_a_template_a_note_the_rubric_or_a_generation_setting_changes_the_hash(
    monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    before = built().prompt_hash
    monkeypatch.setattr(two_step_prompt, name, value)
    assert built().prompt_hash != before


def test_the_notes_the_hash_covers_are_the_ones_the_rulesets_are_shown_with() -> None:
    assert DISCRETION_NOTE in built().verdict.request(ITEM, ["alpha-03"], 1).system


def test_the_crisis_rule_ids_change_the_hash_whatever_their_order() -> None:
    assert (
        built(crisis_rule_ids=frozenset({"alpha-03"})).prompt_hash
        != built(crisis_rule_ids=frozenset()).prompt_hash
    )
    assert (
        built(crisis_rule_ids=frozenset({"alpha-03", "alpha-04"})).prompt_hash
        == built(crisis_rule_ids=frozenset({"alpha-04", "alpha-03"})).prompt_hash
    )


def test_the_parent_limit_changes_the_hash() -> None:
    assert built(parent_max_characters=41).prompt_hash != built().prompt_hash


def test_the_rulesets_and_the_pair_do_not_change_the_hash() -> None:
    assert built(rulesets=(beta_ruleset(),)).prompt_hash == built().prompt_hash


def test_a_ruleset_the_prompt_was_not_built_for_is_refused_by_both_steps() -> None:
    prompt = built(rulesets=(alpha_ruleset(),))
    other = ITEM.model_copy(update={"ruleset_id": "beta"})
    with pytest.raises(VerdictPromptError):
        prompt.hit.request(other, "beta-01")
    with pytest.raises(VerdictPromptError):
        prompt.verdict.request(other, ["beta-01"], 1)


def test_the_schema_of_the_hit_answer_enters_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    before = built().prompt_hash
    changed = {"type": "object", "properties": {"verdict": {"enum": ["yes", "no", "maybe"]}}}
    monkeypatch.setattr(two_step_prompt, "hit_response_schema", lambda: changed)
    assert built().prompt_hash != before


def test_a_ruleset_without_rules_is_refused_with_a_domain_error() -> None:
    empty = alpha_ruleset().model_construct(**{**alpha_ruleset().__dict__, "rules": ()})
    with pytest.raises(VerdictPromptError, match="alpha has no rules"):
        built(rulesets=(empty,))


def test_the_hit_variant_changes_the_hash_and_so_the_version_and_the_budget() -> None:
    plain = built()
    evidence = built(hit_variant=HitVariant.EVIDENCE)
    assert plain.prompt_hash != evidence.prompt_hash
    assert plain.prompt_version != evidence.prompt_version
    assert evidence.hit.request(ITEM, "alpha-01").prompt_version == evidence.prompt_version
    assert evidence.verdict.request(ITEM, ["alpha-01"], 3).prompt_version == (
        evidence.prompt_version
    )


def test_each_variant_has_its_own_stable_hash() -> None:
    assert built(hit_variant=HitVariant.EVIDENCE).prompt_hash == (
        built(hit_variant=HitVariant.EVIDENCE).prompt_hash
    )


def test_no_hit_request_of_one_variant_has_the_cache_key_of_the_other() -> None:
    plain = built().hit
    evidence = built(hit_variant=HitVariant.EVIDENCE).hit
    for rule_id in ("alpha-01", "alpha-02", "alpha-03"):
        assert (
            plain.request(ITEM, rule_id).cache_key() != evidence.request(ITEM, rule_id).cache_key()
        )


def test_the_schema_of_the_evidence_answer_enters_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    before = built().prompt_hash
    changed = {"type": "object", "properties": {"evidence": {"type": "string"}}}
    monkeypatch.setattr(two_step_prompt, "hit_evidence_response_schema", lambda: changed)
    assert built().prompt_hash != before
