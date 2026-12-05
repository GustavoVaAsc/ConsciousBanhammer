"""The guard's inputs for one fold: every row as ids, what did not fit counted and reported."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import Field

from banhammer.core.constants import Verdict
from banhammer.models.constants import LENGTH_QUANTILES
from banhammer.models.guard_input_builder import GuardInputBuilder, GuardPrompt
from banhammer.models.guard_trainer import GuardTrainingExample
from banhammer.models.inner_split import InnerSplit
from banhammer.models.records import ModelsRecord
from banhammer.models.training_records import FoldData, RulesetDefinition, TrainingExample
from banhammer.models.truncated_pairs import TruncatedPair, TruncatedPairs


class GuardLengthReport(ModelsRecord):
    """How the rows of one role fit the window, from their prompt lengths in tokens.

    `rows` are the rows of the role; every row takes part, as in the cross-encoder's run.
    `message_truncated` counts the rows whose message lost its end. `parent_shortened` and
    `parent_dropped` count the rows whose parent was cut to fit the window or the tail budget, or
    dropped altogether. The lengths are of the prompts, without the answer.
    """

    role: str
    window: int
    rows: int
    message_truncated: int
    parent_shortened: int
    parent_dropped: int
    median_tokens: int = Field(ge=0)
    p95_tokens: int = Field(ge=0)
    p99_tokens: int = Field(ge=0)
    max_tokens: int = Field(ge=0)


@dataclass(frozen=True)
class GuardScoringSet:
    """The prompts of rows that are scored, with the rows and the number of rules of each."""

    examples: tuple[TrainingExample, ...]
    prompts: tuple[tuple[int, ...], ...]
    rule_counts: tuple[int, ...]

    def head(self, count: int) -> "GuardScoringSet":
        """The first `count` rows."""
        return GuardScoringSet(
            self.examples[:count], self.prompts[:count], self.rule_counts[:count]
        )

    def cited_rules(
        self,
        rulesets: Mapping[str, RulesetDefinition],
        positions: Sequence[int | None],
        verdicts: Sequence[int],
    ) -> list[str | None]:
        """The rule id cited for each row: null for a V0 verdict or a row with no scored rule."""
        return [
            None
            if position is None or verdict == Verdict.V0.ordinal
            else rulesets[item.ruleset_id].rule_ids[position]
            for item, position, verdict in zip(self.examples, positions, verdicts, strict=True)
        ]


@dataclass(frozen=True)
class GuardFoldInputs:
    """The inputs of a fold: the training examples and the validation and test rows as prompts."""

    train: tuple[GuardTrainingExample, ...]
    validation: GuardScoringSet
    test: GuardScoringSet
    lengths: tuple[GuardLengthReport, ...]
    truncated: TruncatedPairs


class GuardFoldPreparer:
    """Encodes the rows of a fold under the over-length policy of `GuardInputBuilder`.

    Every row trains, validates or is scored, whatever its length: a message that does not fit
    loses its end, as in the cross-encoder, and the cut is counted per role and its pair id kept
    (`TruncatedPairs`). The rules are never cut; a ruleset whose rules leave no room for a message
    raises `GuardInputTooLongError` before anything trains.
    """

    def __init__(
        self,
        builder: GuardInputBuilder,
        rulesets: Mapping[str, RulesetDefinition],
        window: int,
    ) -> None:
        """Take the builder, the rulesets by id and the window, which only the report names."""
        self._builder = builder
        self._rulesets = rulesets
        self._window = window

    def prepare(self, rows: FoldData, split: InnerSplit) -> GuardFoldInputs:
        """The inputs of the fold: training and validation rows from `split`, the test rows.

        Raises:
            GuardInputTooLongError: The rules of a ruleset leave no room for a message token.
        """
        train, train_prompts = self._training(split.train)
        validation, validation_prompts = self._scoring(split.validation)
        test, test_prompts = self._scoring(rows.test)
        roles = (
            ("train", split.train, train_prompts),
            ("validation", split.validation, validation_prompts),
            ("test", rows.test, test_prompts),
        )
        return GuardFoldInputs(
            train=train,
            validation=validation,
            test=test,
            lengths=tuple(self._report(role, prompts) for role, _, prompts in roles),
            truncated=TruncatedPairs(
                pairs=tuple(
                    TruncatedPair(
                        pair_id=item.pair_id,
                        role=role,
                        message_cut=prompt.message_truncated,
                        parent_cut=prompt.parent_cut,
                    )
                    for role, examples, prompts in roles
                    for item, prompt in zip(examples, prompts, strict=True)
                    if prompt.message_truncated or prompt.parent_cut
                )
            ),
        )

    def _training(
        self, examples: Sequence[TrainingExample]
    ) -> tuple[tuple[GuardTrainingExample, ...], list[GuardPrompt]]:
        kept: list[GuardTrainingExample] = []
        prompts: list[GuardPrompt] = []
        for item in examples:
            ruleset = self._rulesets[item.ruleset_id]
            answer = self._builder.answer(item, ruleset)
            with_context = self._prompt(item, ruleset, len(answer), with_context=True)
            without_context = (
                with_context
                if item.message.parent is None or with_context.parent_dropped
                else self._prompt(item, ruleset, len(answer), with_context=False)
            )
            prompts.append(with_context)
            kept.append(
                GuardTrainingExample(
                    with_context=(*with_context.ids, *answer),
                    without_context=(*without_context.ids, *answer),
                    answer_length=len(answer),
                    weight=item.weight,
                )
            )
        return tuple(kept), prompts

    def _scoring(
        self, examples: Sequence[TrainingExample]
    ) -> tuple[GuardScoringSet, list[GuardPrompt]]:
        prompts = [
            self._prompt(
                item,
                self._rulesets[item.ruleset_id],
                self._builder.scoring_reserve,
                with_context=True,
            )
            for item in examples
        ]
        scoring = GuardScoringSet(
            examples=tuple(examples),
            prompts=tuple(prompt.ids for prompt in prompts),
            rule_counts=tuple(len(self._rulesets[item.ruleset_id].rules) for item in examples),
        )
        return scoring, prompts

    def _prompt(
        self, item: TrainingExample, ruleset: RulesetDefinition, reserve: int, *, with_context: bool
    ) -> GuardPrompt:
        return self._builder.prompt(item, ruleset, with_context=with_context, reserve=reserve)

    def _report(self, role: str, prompts: Sequence[GuardPrompt]) -> GuardLengthReport:
        lengths = np.array([len(prompt.ids) for prompt in prompts] or [0])
        median, p95, p99 = (int(value) for value in np.percentile(lengths, LENGTH_QUANTILES))
        return GuardLengthReport(
            role=role,
            window=self._window,
            rows=len(prompts),
            message_truncated=sum(prompt.message_truncated for prompt in prompts),
            parent_shortened=sum(prompt.parent_shortened for prompt in prompts),
            parent_dropped=sum(prompt.parent_dropped for prompt in prompts),
            median_tokens=median,
            p95_tokens=p95,
            p99_tokens=p99,
            max_tokens=int(lengths.max()),
        )
