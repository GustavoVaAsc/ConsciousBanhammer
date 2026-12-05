"""The training input contract: labelled examples in long format and the rulesets they cite.

The models cannot import `pairing` or `labeling` (siblings of this package), so the contract is
owned here, by its consumer. `training_data` joins the pair rows (`pairs.parquet`: fold, role,
ruleset_heldout), the labels and the message texts into these records; nothing here reads them.
Records never reach a log, because they hold message text (H12): errors name ids and counts only.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from pydantic import Field, model_validator

from banhammer.core.constants import Language, Verdict
from banhammer.core.text import clip
from banhammer.models.constants import ALL_DATA_FOLD, FIRST_FOLD, ExampleRole
from banhammer.models.errors import TrainingDataError
from banhammer.models.records import MessageText, ModelsRecord, RuleItem


class RuleEntry(ModelsRecord):
    """One rule of a ruleset: its id and the text of its item."""

    rule_id: str = Field(min_length=1)
    item: RuleItem


class RulesetDefinition(ModelsRecord):
    """The rules of one ruleset, in a fixed order; the model reads one input per rule (doc 6.1)."""

    ruleset_id: str = Field(min_length=1)
    rules: tuple[RuleEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _rule_ids_are_distinct(self) -> Self:
        if len({entry.rule_id for entry in self.rules}) != len(self.rules):
            message = f"{clip(self.ruleset_id)}: rule ids must be distinct"
            raise ValueError(message)
        return self

    @property
    def rule_ids(self) -> tuple[str, ...]:
        """The ids of the rules, in the order of the model's inputs."""
        return tuple(entry.rule_id for entry in self.rules)

    @property
    def items(self) -> tuple[RuleItem, ...]:
        """The rule items, in the order of the model's inputs."""
        return tuple(entry.item for entry in self.rules)


class EvaluationAttributes(ModelsRecord):
    """What the evaluation frame holds beyond the labels and the predictions (`evaluation`).

    The channel is the bootstrap's second level, the language and platform are non-null columns
    and the rest are slice values or null. The closed sets of `cluster_novelty`, `identity_group`
    and `dialect` are checked by `evaluation.parse_frame`, which owns them; `cluster_novelty` is
    usually left null here and set by the evaluation, per fold (D42).
    """

    channel_id: str = Field(min_length=1)
    language: Language
    platform: str = Field(min_length=1)
    rule_type: str | None = Field(default=None, min_length=1)
    contrast_pair_id: str | None = Field(default=None, min_length=1)
    cluster_novelty: str | None = Field(default=None, min_length=1)
    identity_group: str | None = Field(default=None, min_length=1)
    dialect: str | None = Field(default=None, min_length=1)


class TrainingExample(ModelsRecord):
    """One row of a fold: a labelled (message, ruleset) pair with its role in that fold (D42).

    The label is the verdict, the severity and the cited rule ids, primary rule first; the pair
    is on the valid grid of D7, V0 cites no rule and any other verdict cites one or more. With
    an importance-weighted sample (oversampled positives), `inclusion_probability` is the
    probability with which the pair entered the sample, and its weight is the inverse; the
    temperature fit (D9) uses it, the training loss does not (D44, amended 2026-12-05). The
    single source of that probability is the `pair_sampling.parquet` of the enrichment build
    (D44): `training_data` fills this field from it, and nothing here reads the table. A held-out
    ruleset only has test rows, as in `pairing`.
    """

    pair_id: str = Field(min_length=1)
    ruleset_id: str = Field(min_length=1)
    fold: int = Field(ge=FIRST_FOLD)
    role: ExampleRole
    ruleset_heldout: bool
    message: MessageText
    verdict: Verdict
    severity: int
    rule_ids: tuple[str, ...]
    inclusion_probability: float = Field(default=1.0, gt=0, le=1)
    attributes: EvaluationAttributes

    @property
    def weight(self) -> float:
        """The importance weight, used by calibration: the inverse of the inclusion probability."""
        return 1.0 / self.inclusion_probability

    @model_validator(mode="after")
    def _label_is_consistent(self) -> Self:
        if not self.verdict.admits(self.severity):
            message = (
                f"{clip(self.pair_id)}: severity is off the valid grid of {self.verdict.value}"
            )
            raise ValueError(message)
        if bool(self.rule_ids) == (self.verdict is Verdict.V0):
            message = (
                f"{clip(self.pair_id)}: V0 cites no rule and any other verdict cites one or more"
            )
            raise ValueError(message)
        if len(set(self.rule_ids)) != len(self.rule_ids):
            message = f"{clip(self.pair_id)}: a rule is cited twice"
            raise ValueError(message)
        if self.ruleset_heldout and self.role is ExampleRole.TRAIN:
            message = f"{clip(self.pair_id)}: a held out ruleset has no training row"
            raise ValueError(message)
        return self


@dataclass(frozen=True)
class FoldData:
    """The train and test rows of one fold and the rulesets of the whole file, by id."""

    fold: int
    train: tuple[TrainingExample, ...]
    test: tuple[TrainingExample, ...]
    rulesets: Mapping[str, RulesetDefinition]


class TrainingData(ModelsRecord):
    """Every example of every fold and every ruleset they cite, checked as a whole.

    The checks are those of the D42 split that can be made on these records: a pair has one row
    per fold, every example names a known ruleset and cites its rules, no channel is in both the
    train and the test rows of a fold, and no ruleset held out in a fold has a train row there.
    The blocking invariant suite of `pairing` remains the authority on the split itself.
    """

    rulesets: tuple[RulesetDefinition, ...] = Field(min_length=1)
    examples: tuple[TrainingExample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _rulesets_and_citations_are_known(self) -> Self:
        known = self._rulesets_by_id()
        if len(known) != len(self.rulesets):
            message = "a ruleset id is repeated"
            raise ValueError(message)
        for item in self.examples:
            ruleset = known.get(item.ruleset_id)
            if ruleset is None:
                message = f"{clip(item.pair_id)}: unknown ruleset {clip(item.ruleset_id)}"
                raise ValueError(message)
            if not set(item.rule_ids) <= set(ruleset.rule_ids):
                message = (
                    f"{clip(item.pair_id)}: a cited id is not a rule of {clip(item.ruleset_id)}"
                )
                raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _a_pair_has_one_row_per_fold(self) -> Self:
        rows = Counter((item.pair_id, item.fold) for item in self.examples)
        repeated = sum(1 for count in rows.values() if count > 1)
        if repeated:
            message = f"{repeated} (pair, fold) combinations are repeated"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _no_fold_leaks_into_its_own_test_rows(self) -> Self:
        for fold in self.folds:
            train = [item for item in self.examples if item.fold == fold and _is_train(item)]
            test = [item for item in self.examples if item.fold == fold and not _is_train(item)]
            shared = {item.attributes.channel_id for item in train} & {
                item.attributes.channel_id for item in test
            }
            if shared:
                message = f"fold {fold}: {len(shared)} channel(s) are in the train and test rows"
                raise ValueError(message)
            held_out = {item.ruleset_id for item in test if item.ruleset_heldout}
            if held_out & {item.ruleset_id for item in train}:
                message = f"fold {fold}: a held out ruleset has train rows"
                raise ValueError(message)
        return self

    @property
    def folds(self) -> tuple[int, ...]:
        """The folds that have at least one row, in order."""
        return tuple(sorted({item.fold for item in self.examples}))

    def fold(self, fold: int) -> FoldData:
        """The rows of `fold` by role, with the rulesets.

        Raises:
            TrainingDataError: The fold has no rows, or no training rows.
        """
        rows = [item for item in self.examples if item.fold == fold]
        if not rows:
            message = f"fold {fold} has no rows"
            raise TrainingDataError(message)
        train = tuple(item for item in rows if _is_train(item))
        if not train:
            message = f"fold {fold} has no training rows"
            raise TrainingDataError(message)
        test = tuple(item for item in rows if not _is_train(item))
        return FoldData(fold=fold, train=train, test=test, rulesets=self._rulesets_by_id())

    def all_data(self) -> FoldData:
        """Every unique pair as one training row, for the model trained on all the data.

        The long table repeats a pair in each fold, as a training row in some and as the test row
        in one, so the pairs are taken once, by pair id, from the lowest fold that has them; the
        synthetic training-only examples are pairs like the others and are taken once too. A row
        that was a test row becomes a training row (and no ruleset is held out), and there are no
        test rows, so the result is a `FoldData` of fold `ALL_DATA_FOLD`.

        Raises:
            TrainingDataError: Two rows of one pair differ in more than their fold, role and
                held-out flag.
        """
        unique: dict[str, TrainingExample] = {}
        for item in sorted(self.examples, key=lambda row: (row.fold, row.pair_id)):
            row = item.model_copy(
                update={"fold": FIRST_FOLD, "role": ExampleRole.TRAIN, "ruleset_heldout": False}
            )
            if unique.setdefault(row.pair_id, row) != row:
                message = f"{clip(row.pair_id)}: its rows differ between folds"
                raise TrainingDataError(message)
        rows = tuple(sorted(unique.values(), key=lambda row: row.pair_id))
        return FoldData(fold=ALL_DATA_FOLD, train=rows, test=(), rulesets=self._rulesets_by_id())

    def _rulesets_by_id(self) -> dict[str, RulesetDefinition]:
        return {ruleset.ruleset_id: ruleset for ruleset in self.rulesets}


def _is_train(item: TrainingExample) -> bool:
    return item.role is ExampleRole.TRAIN
