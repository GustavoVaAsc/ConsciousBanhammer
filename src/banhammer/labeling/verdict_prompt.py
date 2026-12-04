"""The Stage-1 prompt `verdict-v1`: the Verdict Standard as a rubric, the ruleset, and the pair."""

import hashlib
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import (
    JUDGE_TEMPERATURE,
    MAX_CITED_RULES,
    PROMPT_HASH_LENGTH,
    SHUFFLE_SEED_BYTES,
    SHUFFLE_SEED_MODULUS,
    VERDICT_EXAMPLES_HEADER,
    VERDICT_MAX_COMPLETION_TOKENS,
    VERDICT_PROMPT_VERSION,
    VERDICT_RUBRIC,
    VERDICT_RULESET_HEADER,
    VERDICT_SCHEMA_VERSION,
    VERDICT_SYSTEM_TEMPLATE,
    VERDICT_USER_TEMPLATE,
    VERDICT_VERSION_SEPARATOR,
)
from banhammer.labeling.errors import VerdictPromptError
from banhammer.labeling.records import JudgeRequest
from banhammer.labeling.settings import JudgeModelSettings
from banhammer.labeling.verdict_answer import VerdictAnswer, verdict_answer_model
from banhammer.labeling.verdict_examples import FewShotExample
from banhammer.labeling.verdict_rendering import (
    CRISIS_NOTE,
    DISCRETION_NOTE,
    render_ruleset,
    render_system,
    render_user,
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


class ShuffleSeeder:
    """Derives the seed that shuffles the rule ids of a pair from the pair id (D17).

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
    schema: dict[str, object]
    answer_model: type[VerdictAnswer]


class VerdictPrompt:
    """Builds the judge request of one pair under the prompt `verdict-v1`.

    The system turn is the rubric of the Verdict Standard, the worked examples and the ruleset,
    the same for every pair of a ruleset, so the server computes that prefix once per ruleset
    when the pairs come sorted by ruleset (D17). The user turn is the rule ids of the ruleset in
    an order shuffled from the pair's seed, the parent and the target. The schema and the answer
    model are those of the ruleset, so the judge can cite only its rules.

    The shuffle of the ids in the user turn does not debias the order of the rules: the system
    turn lists them in the ruleset's fixed order, and that order is the one a position bias would
    follow. The check is the position-bias metric of the Stage-1 metrics (the normalized position
    of the cited primary rule in its ruleset, against the uniform expectation), which the
    calibration gate compares with the human labels.

    The prompt version of every request is `verdict-v1+<hash>`, where the hash covers everything
    verdict-specific that is not per ruleset: the rubric, the worked examples, the system and user
    templates and headers, the discretion and crisis notes, the crisis rule ids, the number of
    citations the schema admits, the version of the schema builder, the temperature, the token
    limit and the parent cut. A change to any of them gets its own budget and its own cache keys,
    so labels made from different texts never share a version. The ruleset text is not in the
    hash: it changes the cache key of its own pairs.

    The parent is cut from its start down to `parent_max_characters`, keeping its tail, as the
    classifier does with its 128 tokens (D16); the characters are an approximation, because the
    tokenizer of the classifier is not available here.
    """

    def __init__(
        self,
        judge: JudgeModelSettings,
        rulesets: Sequence[Ruleset],
        examples: Sequence[FewShotExample],
        crisis_rule_ids: Collection[str],
        parent_max_characters: int,
    ) -> None:
        """Take the judge, the rulesets, the worked examples, the crisis rule ids and the cut."""
        self._judge = judge
        self._parent_max_characters = parent_max_characters
        self._prompt_hash = _content_hash(examples, crisis_rule_ids, parent_max_characters)
        self._kits = {
            ruleset.ruleset_id: self._kit(ruleset, examples, crisis_rule_ids)
            for ruleset in rulesets
        }

    @property
    def prompt_hash(self) -> str:
        """The first hex characters of the sha256 of the verdict-specific content."""
        return self._prompt_hash

    @property
    def prompt_version(self) -> str:
        """The version of every request: the prompt name and the hash of its content."""
        return f"{VERDICT_PROMPT_VERSION}{VERDICT_VERSION_SEPARATOR}{self._prompt_hash}"

    def answer_model(self, ruleset_id: str) -> type[VerdictAnswer]:
        """The model that validates an answer under `ruleset_id`.

        Raises:
            VerdictPromptError: The prompt was not built for this ruleset.
        """
        return self._kit_of(ruleset_id).answer_model

    def request(self, item: VerdictItem, shuffle_seed: int) -> JudgeRequest:
        """The request for `item`, with its rule ids shuffled from `shuffle_seed`.

        Raises:
            VerdictPromptError: The prompt was not built for the ruleset of the pair.
        """
        kit = self._kit_of(item.ruleset_id)
        order = [
            kit.rule_ids[index] for index in self._permutation(len(kit.rule_ids), shuffle_seed)
        ]
        return JudgeRequest(
            model=self._judge.model,
            revision=self._judge.revision,
            prompt_version=self.prompt_version,
            system=kit.system,
            user=render_user(order, self._cut(item.parent), item.message),
            response_schema=kit.schema,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=VERDICT_MAX_COMPLETION_TOKENS,
        )

    @staticmethod
    def _kit(
        ruleset: Ruleset, examples: Sequence[FewShotExample], crisis_rule_ids: Collection[str]
    ) -> _RulesetKit:
        rule_ids = tuple(rule.rule_id for rule in ruleset.rules)
        block = render_ruleset(ruleset, crisis_rule_ids)
        return _RulesetKit(
            rule_ids=rule_ids,
            system=render_system(VERDICT_RUBRIC, examples, block),
            schema=verdict_response_schema(rule_ids),
            answer_model=verdict_answer_model(rule_ids),
        )

    def _kit_of(self, ruleset_id: str) -> _RulesetKit:
        try:
            return self._kits[ruleset_id]
        except KeyError:
            message = f"the verdict prompt was not built for the ruleset {ruleset_id!r}"
            raise VerdictPromptError(message) from None

    def _cut(self, parent: str | None) -> str | None:
        if parent is None:
            return None
        return parent[-self._parent_max_characters :]

    @staticmethod
    def _permutation(size: int, seed: int) -> list[int]:
        return [int(index) for index in np.random.default_rng(seed).permutation(size)]


def _content_hash(
    examples: Sequence[FewShotExample],
    crisis_rule_ids: Collection[str],
    parent_max_characters: int,
) -> str:
    parts = (
        str(VERDICT_SCHEMA_VERSION),
        str(parent_max_characters),
        str(MAX_CITED_RULES),
        repr(JUDGE_TEMPERATURE),
        str(VERDICT_MAX_COMPLETION_TOKENS),
        VERDICT_RUBRIC,
        VERDICT_SYSTEM_TEMPLATE,
        VERDICT_USER_TEMPLATE,
        VERDICT_EXAMPLES_HEADER,
        VERDICT_RULESET_HEADER,
        DISCRETION_NOTE,
        CRISIS_NOTE,
        ",".join(sorted(crisis_rule_ids)),
        *(example.model_dump_json() for example in examples),
    )
    digest = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()
    return digest[:PROMPT_HASH_LENGTH]
