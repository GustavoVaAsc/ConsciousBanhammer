"""Step B of the Stage-1 judge: the prompt that gives the verdict on the flagged rules."""

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import (
    JUDGE_TEMPERATURE,
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    RULESET_ID_COLUMN,
    SHUFFLE_SEED_BYTES,
    SHUFFLE_SEED_MODULUS,
    TEXT_COLUMN,
    VERDICT_EXAMPLES_HEADER,
    VERDICT_MAX_COMPLETION_TOKENS,
    VERDICT_RUBRIC,
    VERDICT_TOP_LOGPROBS,
)
from banhammer.labeling.errors import VerdictPromptError
from banhammer.labeling.prompt_settings import PromptSettings
from banhammer.labeling.records import JudgeRequest
from banhammer.labeling.verdict_answer import VerdictAnswer, verdict_answer_model
from banhammer.labeling.verdict_examples import FewShotExample
from banhammer.labeling.verdict_rendering import (
    cut_parent,
    render_example,
    render_examples,
    render_ruleset,
    render_verdict_system,
    render_verdict_user,
)
from banhammer.labeling.verdict_schema import verdict_response_schema
from banhammer.rules import Ruleset


class VerdictItem(BaseModel):
    """One pair as the prompt needs it: its ids, the parent text if any, and the target text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pair_id: str
    ruleset_id: str
    parent: str | None
    message: str

    @classmethod
    def from_row(cls, record: Mapping[str, object]) -> Self:
        """The item of a row of the pairs with their text, which has the columns of `pair_items`."""
        return cls.model_validate(
            {
                "pair_id": record[PAIR_ID_COLUMN],
                "ruleset_id": record[RULESET_ID_COLUMN],
                "parent": record[PARENT_TEXT_COLUMN],
                "message": record[TEXT_COLUMN],
            }
        )


class ShuffleSeeder:
    """Derives the seed that shuffles the hit rules of a pair from the pair id (D17).

    The seed is a hash of the base seed of the run and the pair id, so it is the same for the
    same pair in every run and independent between pairs. It is stored with the label, so the
    prompt of any pair can be rebuilt exactly.
    """

    def __init__(self, base_seed: int) -> None:
        """Take the base seed, from the `core` section of `params.yaml`."""
        self._base_seed = base_seed

    def seed(self, pair_id: str) -> int:
        """The shuffle seed of `pair_id`, between 0 and `SHUFFLE_SEED_MODULUS`, excluded."""
        digest = hashlib.sha256(f"{self._base_seed}:{pair_id}".encode()).digest()
        return int.from_bytes(digest[:SHUFFLE_SEED_BYTES], "big") % SHUFFLE_SEED_MODULUS


@dataclass(frozen=True)
class _RulesetKit:
    rule_ids: tuple[str, ...]
    system: str
    answer_model: type[VerdictAnswer]


class VerdictPrompt:
    """Builds the judge request that gives the verdict of a pair on the rules flagged as hits.

    The system turn is the rubric of the Verdict Standard, the worked examples of the violation
    classes and the whole ruleset, the same for every pair of a ruleset, so the server computes
    that prefix once per ruleset when the pairs come sorted by ruleset (D17). The user turn is
    the parent, the target and the hit rules: the rule ids of the pair the detector flagged, in
    an order shuffled from the pair's seed. The schema admits only those ids, written after the
    verdict and the severity, so the model decides before it cites. The answer model is that of
    the ruleset, so the judge can cite only its rules.

    The shuffle of the ids in the user turn does not debias the order of the rules: the system
    turn lists them in the ruleset's fixed order, and that order is the one a position bias would
    follow. The check is the position-bias metric of the Stage-1 metrics (the normalized position
    of the cited primary rule in its ruleset, against the uniform expectation), which the
    calibration gate compares with the human labels.

    Every request carries the `prompt_version` it is given, which `TwoStepPrompt` makes from a
    hash of both steps' texts and examples. The parent is cut from its start down to
    `parent_max_characters`, keeping its tail, as the classifier does with its 128 tokens (D16);
    the characters are an approximation, because the tokenizer of the classifier is not
    available here.
    """

    def __init__(
        self,
        settings: PromptSettings,
        prompt_version: str,
        rulesets: Sequence[Ruleset],
        examples: Sequence[FewShotExample],
    ) -> None:
        """Take the shared settings, the version of every request, the rulesets and the examples.

        Only the examples of a violation are shown: a pass is what the detector's own examples
        teach, and this step is asked about rules that were flagged.
        """
        self._settings = settings
        self._prompt_version = prompt_version
        shown = [
            render_example(number, example, example.answer.model_dump_json())
            for number, example in enumerate(
                (example for example in examples if example.answer.verdict is not Verdict.V0),
                start=1,
            )
        ]
        self._examples = render_examples(VERDICT_EXAMPLES_HEADER, shown)
        self._kits = {ruleset.ruleset_id: self._kit(ruleset) for ruleset in rulesets}

    def answer_model(self, ruleset_id: str) -> type[VerdictAnswer]:
        """The model that validates an answer under `ruleset_id`.

        Raises:
            VerdictPromptError: The prompt was not built for this ruleset.
        """
        return self._kit_of(ruleset_id).answer_model

    def request(
        self, item: VerdictItem, hit_rule_ids: Sequence[str], shuffle_seed: int
    ) -> JudgeRequest:
        """The request for `item` about `hit_rule_ids`, shuffled from `shuffle_seed`.

        Raises:
            VerdictPromptError: The prompt was not built for the ruleset of the pair, or the hit
                rules are none, repeated or not rules of the ruleset.
        """
        kit = self._kit_of(item.ruleset_id)
        self._require_hit_rules(kit, hit_rule_ids)
        order = [
            hit_rule_ids[index] for index in self._permutation(len(hit_rule_ids), shuffle_seed)
        ]
        asked = [rule_id for rule_id in kit.rule_ids if rule_id in hit_rule_ids]
        return JudgeRequest(
            model=self._settings.judge.model,
            revision=self._settings.judge.revision,
            prompt_version=self._prompt_version,
            system=kit.system,
            user=render_verdict_user(
                order, cut_parent(item.parent, self._settings.parent_max_characters), item.message
            ),
            response_schema=verdict_response_schema(asked),
            temperature=JUDGE_TEMPERATURE,
            max_tokens=VERDICT_MAX_COMPLETION_TOKENS,
            top_logprobs=VERDICT_TOP_LOGPROBS,
        )

    def _kit(self, ruleset: Ruleset) -> _RulesetKit:
        rule_ids = tuple(rule.rule_id for rule in ruleset.rules)
        block = render_ruleset(ruleset, self._settings.crisis_rule_ids)
        return _RulesetKit(
            rule_ids=rule_ids,
            system=render_verdict_system(VERDICT_RUBRIC, self._examples, block),
            answer_model=verdict_answer_model(rule_ids),
        )

    def _kit_of(self, ruleset_id: str) -> _RulesetKit:
        try:
            return self._kits[ruleset_id]
        except KeyError:
            message = f"the verdict prompt was not built for the ruleset {ruleset_id!r}"
            raise VerdictPromptError(message) from None

    @staticmethod
    def _require_hit_rules(kit: _RulesetKit, hit_rule_ids: Sequence[str]) -> None:
        repeated = any(count > 1 for count in Counter(hit_rule_ids).values())
        if not hit_rule_ids or repeated or not set(hit_rule_ids) <= set(kit.rule_ids):
            message = "the hit rules of a pair must be one or more distinct rules of its ruleset"
            raise VerdictPromptError(message)

    @staticmethod
    def _permutation(size: int, seed: int) -> list[int]:
        return [int(index) for index in np.random.default_rng(seed).permutation(size)]
