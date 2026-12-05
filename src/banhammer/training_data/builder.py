"""Builds the training data from the pairs with folds, the sampling design and the labels."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import polars as pl
from pydantic import ValidationError

from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import MinorPairScreen
from banhammer.models import TrainingData, TrainingExample
from banhammer.rules import Ruleset
from banhammer.training_data.constants import Column, LeftOutReason
from banhammer.training_data.dev_holdout import DevHoldOut
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.example_factory import ExampleFactory, SourcedExample
from banhammer.training_data.extra_expander import ExtraExpander
from banhammer.training_data.label_resolver import PairLabelResolver, ResolvedLabels
from banhammer.training_data.minor_exclusion import MinorExclusion
from banhammer.training_data.pool_rows import PoolRows
from banhammer.training_data.records import ExtraExample, TrainingDataReport
from banhammer.training_data.report_counts import BuildFacts, build_report
from banhammer.training_data.ruleset_catalog import RulesetCatalog
from banhammer.training_data.settings import TrainingDataSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildInputs:
    """Everything one build reads, as the stores return it.

    `pairs` is the long pairs table (one row per pair and fold, with role and held-out flag and
    the parent text), `sampling` the design of the pool (`pair_id`, `source`,
    `inclusion_probability`), `messages` the text of each message (`message_id`, `text`),
    `channels` the channel of each message (`message_id`, `channel_id`) and `labels` the Step-B
    labels. `human` are the owner's labels in force by pair id and `dev_pair_ids` the owner's dev
    draw. `extras` are optional labelled examples from outside the pool, for training only.
    """

    pairs: pl.DataFrame
    sampling: pl.DataFrame
    messages: pl.DataFrame
    channels: pl.DataFrame
    rulesets: tuple[Ruleset, ...]
    labels: pl.DataFrame
    human: Mapping[str, HumanVerdictLabel]
    dev_pair_ids: frozenset[str]
    extras: tuple[ExtraExample, ...] = field(default=())


@dataclass(frozen=True)
class TrainingDataBuild:
    """The training data and the report of the build that made them."""

    data: TrainingData
    report: TrainingDataReport


class TrainingDataBuilder:
    """Builds `TrainingData`: one row per (pair, fold), with the label of the pair on each.

    A pair takes the owner's label when there is one and otherwise the lead model's. A pair with
    no label is left out and counted, never made a V0 (D43), but the build stops when the Step-B
    labels have no row for a pair (a partial run) or when more than
    `training_data.max_unlabelled_fraction` of the pairs are unlabelled. A pair the minors guard
    flags is left out of every fold, and an extra example it flags is left out and counted
    (`synthetic_minor_excluded`, D44). The owner's dev draw is held out of training: the
    training rows of every message of a dev pair, and those that reply to one, are left out,
    because the dev pairs are the gold set the model is checked against; their test rows stay,
    with the owner's label (D43, which keeps the dev draw out of the pilot; D42 is silent on
    training). The inclusion probability of a pair is the one of the sampling design (D44).
    `TrainingData` then checks the split on the rows: a pair once per fold, no channel on both
    sides of a fold, no held-out ruleset in a training row.
    """

    def __init__(self, settings: TrainingDataSettings, screen: MinorPairScreen) -> None:
        """Take the tolerance for unlabelled pairs and the minors screen."""
        self._settings = settings
        self._minors = MinorExclusion(screen)

    def build(self, inputs: BuildInputs) -> TrainingDataBuild:
        """Build the training data of `inputs`.

        Raises:
            TrainingDataBuildError: An input is incomplete or inconsistent, too many pairs are
                unlabelled, a row is not a valid example, the rows leak across a fold, or no row
                is left. Messages give ids and counts, never message text.
        """
        catalog = RulesetCatalog(inputs.rulesets)
        catalog.require({*inputs.pairs[Column.RULESET_ID], *(e.ruleset_id for e in inputs.extras)})
        dev = DevHoldOut(inputs.pairs, inputs.dev_pair_ids)
        extras, extras_excluded = self._minors.split_extras(inputs.extras)
        pairs, minors = self._minors.split(inputs.pairs, inputs.messages)
        resolved = PairLabelResolver(inputs.labels, inputs.human).resolve(pairs[Column.PAIR_ID])
        fraction = self._unlabelled_fraction(resolved, pairs)
        labelled = pairs.join(
            resolved.labels, on=Column.PAIR_ID, how="inner", maintain_order="left"
        )
        trainable, held_back = dev.split(labelled)
        factory = ExampleFactory(catalog)
        rows = [
            *factory.make_all(
                PoolRows(inputs.sampling, inputs.messages, inputs.channels).drafts(trainable)
            ),
            *self._extra_examples(factory, extras, inputs.pairs),
        ]
        if not rows:
            message = "no example is left: every pair is unlabelled, flagged or in the dev draw"
            raise TrainingDataBuildError(message)
        data = self._contract(catalog, rows)
        facts = BuildFacts(
            pairs=inputs.pairs[Column.PAIR_ID].n_unique(),
            left_out=pl.concat(
                [minors, self._unlabelled(pairs, resolved), held_back.select(minors.columns)]
            ),
            resolved=resolved,
            unlabelled_fraction=fraction,
            dev_pairs=len(inputs.dev_pair_ids),
            synthetic_examples=len(extras),
            synthetic_minor_excluded=extras_excluded,
        )
        report = build_report(rows, facts)
        logger.info(
            "built %d rows of %d pairs, %d rows left out of %d pair rows",
            report.rows,
            report.pairs,
            facts.left_out.height,
            inputs.pairs.height,
        )
        return TrainingDataBuild(data, report)

    def _unlabelled_fraction(self, resolved: ResolvedLabels, pairs: pl.DataFrame) -> float:
        unlabelled = resolved.unlabelled
        no_row = unlabelled.filter(pl.col(Column.REASON) == LeftOutReason.NO_LABEL.value).height
        if no_row:
            message = (
                f"the Step-B labels have no row for {no_row} pair(s) and the owner none: "
                "a partial labelling run must not feed training"
            )
            raise TrainingDataBuildError(message)
        fraction = unlabelled.height / max(pairs[Column.PAIR_ID].n_unique(), 1)
        if fraction > self._settings.max_unlabelled_fraction:
            message = (
                f"{unlabelled.height} of {pairs[Column.PAIR_ID].n_unique()} pairs are unlabelled "
                f"({fraction:.4f}), above training_data.max_unlabelled_fraction "
                f"{self._settings.max_unlabelled_fraction}"
            )
            raise TrainingDataBuildError(message)
        return fraction

    @staticmethod
    def _extra_examples(
        factory: ExampleFactory, extras: Sequence[ExtraExample], pairs: pl.DataFrame
    ) -> list[SourcedExample]:
        if not extras:
            return []
        return factory.make_all(ExtraExpander(pairs).drafts(extras))

    @staticmethod
    def _contract(catalog: RulesetCatalog, rows: list[SourcedExample]) -> TrainingData:
        examples: tuple[TrainingExample, ...] = tuple(item.example for item in rows)
        try:
            return TrainingData(rulesets=catalog.definitions(), examples=examples)
        except ValidationError as error:
            first = error.errors(include_input=False, include_url=False)[0]["msg"]
            message = f"the rows are inconsistent ({error.error_count()}): {first}"
            raise TrainingDataBuildError(message) from None

    @staticmethod
    def _unlabelled(pairs: pl.DataFrame, resolved: ResolvedLabels) -> pl.DataFrame:
        return pairs.select(Column.PAIR_ID).join(
            resolved.unlabelled, on=Column.PAIR_ID, how="inner"
        )
