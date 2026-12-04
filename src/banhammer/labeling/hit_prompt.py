"""Step A of the Stage-1 judge: the prompt that asks whether a message breaks one rule."""

from collections.abc import Sequence
from dataclasses import dataclass

from banhammer.labeling.constants import (
    HIT_EVIDENCE_MAX_CHARACTERS,
    HIT_EVIDENCE_MAX_COMPLETION_TOKENS,
    HIT_EVIDENCE_MAX_WORDS,
    HIT_EVIDENCE_RUBRIC,
    HIT_EVIDENCE_USER_TEMPLATE,
    HIT_EXAMPLES_HEADER,
    HIT_RUBRIC,
    HIT_USER_TEMPLATE,
    JUDGE_TEMPERATURE,
    MAX_COMPLETION_TOKENS,
    VERDICT_TOP_LOGPROBS,
    HitLabel,
    HitVariant,
)
from banhammer.labeling.errors import VerdictPromptError
from banhammer.labeling.hit_answer import (
    EvidenceHitAnswer,
    HitAnswer,
    hit_evidence_response_schema,
    hit_response_schema,
)
from banhammer.labeling.hit_examples import HitExample
from banhammer.labeling.prompt_settings import PromptSettings
from banhammer.labeling.records import JudgeRequest
from banhammer.labeling.verdict_prompt import VerdictItem
from banhammer.labeling.verdict_rendering import (
    cut_parent,
    render_community,
    render_evidence_answer,
    render_example,
    render_examples,
    render_hit_system,
    render_hit_user,
    render_rule,
)
from banhammer.rules import Ruleset


@dataclass(frozen=True)
class _RulesetKit:
    community: str
    rules: dict[str, str]


@dataclass(frozen=True)
class _VariantKit:
    rubric: str
    user_template: str
    schema: dict[str, object]
    max_tokens: int
    answer_model: type[HitAnswer]


def _variant_kit(variant: HitVariant) -> _VariantKit:
    if variant is HitVariant.EVIDENCE:
        return _VariantKit(
            rubric=HIT_EVIDENCE_RUBRIC,
            user_template=HIT_EVIDENCE_USER_TEMPLATE,
            schema=hit_evidence_response_schema(),
            max_tokens=HIT_EVIDENCE_MAX_COMPLETION_TOKENS,
            answer_model=EvidenceHitAnswer,
        )
    return _VariantKit(
        rubric=HIT_RUBRIC,
        user_template=HIT_USER_TEMPLATE,
        schema=hit_response_schema(),
        max_tokens=MAX_COMPLETION_TOKENS,
        answer_model=HitAnswer,
    )


def _quote_of(message: str) -> str:
    words = message.split()[:HIT_EVIDENCE_MAX_WORDS]
    return " ".join(words)[:HIT_EVIDENCE_MAX_CHARACTERS]


def _written_answer(example: HitExample, variant: HitVariant) -> str:
    """The answer of a worked example as the judge of `variant` is to write it.

    The approved examples have no quote, so the evidence of a yes example is its message, cut to
    the first `HIT_EVIDENCE_MAX_WORDS` words, which is how long the rubric lets a quote be, and
    that of a no example is empty.
    """
    if variant is HitVariant.EVIDENCE:
        yes = example.answer.verdict is HitLabel.YES
        return render_evidence_answer(
            _quote_of(example.message) if yes else "", example.answer.verdict.value
        )
    return example.answer.model_dump_json()


class HitPrompt:
    """Builds the judge request that asks whether the target of a pair breaks one rule.

    The system turn is the rubric and the binary worked examples, the same for every request.
    The user turn is the community, the parent, the target and last the one rule with its scope,
    exceptions and sanction hint, so the calls of one pair, one per rule of the ruleset, share
    the long prefix up to the rule and the server computes it once per pair. The answer is yes
    or no and the request asks for the logprobs of the answer, which give P(yes)
    (`verdict_logprobs`). With the evidence variant (`PromptSettings.hit_variant`) the answer is
    first a quote of the target and then yes or no; the rubric, the examples, the last line of
    the user turn, the schema and the token limit are those of the variant, and P(yes) is read
    from the verdict token that follows the quote.

    Every request carries the `prompt_version` it is given, which `TwoStepPrompt` makes from a
    hash of both steps' texts and examples. The parent is cut from its start down to
    `parent_max_characters`, keeping its tail, as the classifier does with its 128 tokens (D16).
    """

    def __init__(
        self,
        settings: PromptSettings,
        prompt_version: str,
        rulesets: Sequence[Ruleset],
        examples: Sequence[HitExample],
    ) -> None:
        """Take the shared settings, the version of every request, the rulesets and the examples.

        Raises:
            VerdictPromptError: A ruleset has no rules.
        """
        empty = [ruleset.ruleset_id for ruleset in rulesets if not ruleset.rules]
        if empty:
            message = f"ruleset {empty[0]} has no rules, so there is nothing to ask about"
            raise VerdictPromptError(message)
        self._settings = settings
        self._prompt_version = prompt_version
        self._variant = _variant_kit(settings.hit_variant)
        shown = [
            render_example(number, example, _written_answer(example, settings.hit_variant))
            for number, example in enumerate(examples, start=1)
        ]
        self._system = render_hit_system(
            self._variant.rubric, render_examples(HIT_EXAMPLES_HEADER, shown)
        )
        self._kits = {
            ruleset.ruleset_id: _RulesetKit(
                community=render_community(ruleset),
                rules={
                    rule.rule_id: render_rule(rule, crisis=rule.rule_id in settings.crisis_rule_ids)
                    for rule in ruleset.rules
                },
            )
            for ruleset in rulesets
        }

    @property
    def answer_model(self) -> type[HitAnswer]:
        """The model that validates an answer of the variant of this prompt."""
        return self._variant.answer_model

    def rule_ids(self, ruleset_id: str) -> tuple[str, ...]:
        """The rule ids of `ruleset_id` in the order of the ruleset.

        Raises:
            VerdictPromptError: The prompt was not built for this ruleset.
        """
        return tuple(self._kit_of(ruleset_id).rules)

    def request(self, item: VerdictItem, rule_id: str) -> JudgeRequest:
        """The request that asks whether the target of `item` breaks the rule `rule_id`.

        Raises:
            VerdictPromptError: The prompt was not built for the ruleset of the pair, or the
                ruleset has no such rule.
        """
        kit = self._kit_of(item.ruleset_id)
        try:
            rule = kit.rules[rule_id]
        except KeyError:
            message = f"the ruleset {item.ruleset_id!r} has no rule {rule_id!r}"
            raise VerdictPromptError(message) from None
        parent = cut_parent(item.parent, self._settings.parent_max_characters)
        return JudgeRequest(
            model=self._settings.judge.model,
            revision=self._settings.judge.revision,
            prompt_version=self._prompt_version,
            system=self._system,
            user=render_hit_user(
                kit.community, parent, item.message, rule, self._variant.user_template
            ),
            response_schema=self._variant.schema,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=self._variant.max_tokens,
            top_logprobs=VERDICT_TOP_LOGPROBS,
        )

    def _kit_of(self, ruleset_id: str) -> _RulesetKit:
        try:
            return self._kits[ruleset_id]
        except KeyError:
            message = f"the hit prompt was not built for the ruleset {ruleset_id!r}"
            raise VerdictPromptError(message) from None
