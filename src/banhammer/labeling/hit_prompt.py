"""Step A of the Stage-1 judge: the prompt that asks whether a message breaks one rule."""

from collections.abc import Sequence
from dataclasses import dataclass

from banhammer.labeling.constants import (
    HIT_EXAMPLES_HEADER,
    HIT_RUBRIC,
    JUDGE_TEMPERATURE,
    MAX_COMPLETION_TOKENS,
    VERDICT_TOP_LOGPROBS,
)
from banhammer.labeling.errors import VerdictPromptError
from banhammer.labeling.hit_answer import hit_response_schema
from banhammer.labeling.hit_examples import HitExample
from banhammer.labeling.prompt_settings import PromptSettings
from banhammer.labeling.records import JudgeRequest
from banhammer.labeling.verdict_prompt import VerdictItem
from banhammer.labeling.verdict_rendering import (
    cut_parent,
    render_community,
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


class HitPrompt:
    """Builds the judge request that asks whether the target of a pair breaks one rule.

    The system turn is the rubric and the binary worked examples, the same for every request.
    The user turn is the community, the parent, the target and last the one rule with its scope,
    exceptions and sanction hint, so the calls of one pair, one per rule of the ruleset, share
    the long prefix up to the rule and the server computes it once per pair. The answer is yes
    or no and the request asks for the logprobs of the answer, which give P(yes)
    (`verdict_logprobs`).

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
        shown = [
            render_example(number, example, example.answer.model_dump_json())
            for number, example in enumerate(examples, start=1)
        ]
        self._system = render_hit_system(HIT_RUBRIC, render_examples(HIT_EXAMPLES_HEADER, shown))
        self._schema = hit_response_schema()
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
            user=render_hit_user(kit.community, parent, item.message, rule),
            response_schema=self._schema,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=MAX_COMPLETION_TOKENS,
            top_logprobs=VERDICT_TOP_LOGPROBS,
        )

    def _kit_of(self, ruleset_id: str) -> _RulesetKit:
        try:
            return self._kits[ruleset_id]
        except KeyError:
            message = f"the hit prompt was not built for the ruleset {ruleset_id!r}"
            raise VerdictPromptError(message) from None
