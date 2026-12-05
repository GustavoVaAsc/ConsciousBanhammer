"""The predictions frame of one fold, in the format the evaluation reads (D7, D9, D42)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl
import torch.nn.functional as F

from banhammer.core.constants import Verdict
from banhammer.models.constants import (
    HELD_OUT_SPLIT,
    NO_CONTEXT,
    PROBABILITY_COLUMNS,
    REPLY_LINK_CONTEXT,
    SEEN_SPLIT,
    PredictionColumn,
)
from banhammer.models.errors import TrainingDataError
from banhammer.models.joint_decoder import JointDecision, JointDecoder
from banhammer.models.scoring import CollectedScores
from banhammer.models.temperature import TemperatureScaler
from banhammer.models.training_records import RulesetDefinition, TrainingExample

SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    PredictionColumn.PAIR_ID: pl.String,
    PredictionColumn.RULESET_ID: pl.String,
    PredictionColumn.CHANNEL_ID: pl.String,
    PredictionColumn.GOLD_VERDICT: pl.String,
    PredictionColumn.PRED_VERDICT: pl.String,
    PredictionColumn.GOLD_SEVERITY: pl.Int64,
    PredictionColumn.PRED_SEVERITY: pl.Int64,
    PredictionColumn.GOLD_RULE: pl.String,
    PredictionColumn.PRED_RULE: pl.String,
    **dict.fromkeys(PROBABILITY_COLUMNS, pl.Float64),
    PredictionColumn.CONTRAST_PAIR_ID: pl.String,
    PredictionColumn.LANGUAGE: pl.String,
    PredictionColumn.PLATFORM: pl.String,
    PredictionColumn.RULE_TYPE: pl.String,
    PredictionColumn.SPLIT: pl.String,
    PredictionColumn.CLUSTER_NOVELTY: pl.String,
    PredictionColumn.CONTEXT_SOURCE: pl.String,
    PredictionColumn.IDENTITY_GROUP: pl.String,
    PredictionColumn.DIALECT: pl.String,
}
VERDICTS = list(Verdict)


@dataclass(frozen=True)
class PredictionResult:
    """The frame of a fold and the share of raw predictions that left the valid grid (doc 6.2)."""

    frame: pl.DataFrame
    off_grid_share: float


class PredictionFrameBuilder:
    """Turns the scores of the test rows of a fold into the frame `evaluation.parse_frame` reads.

    The verdict logits and the severity log-probabilities are divided by the temperature (D9)
    and the verdict and severity are decoded jointly on the valid grid (D7). The four
    probability columns are the distribution of the decoded verdict
    (`JointDecision.verdict_probabilities`): `parse_frame` demands that the predicted verdict is
    the most probable one, which the verdict head's own softmax need not satisfy once the
    severity has a say. The rule cited is the item with the top violation score, left null for a
    V0 prediction, which cites nothing, and for the flat baseline. The columns of the examples
    that no model computes (contrast pair, rule type, cluster novelty, identity group, dialect)
    are copied as they are. Every column is there and the fold is not: `pool_folds`
    adds it.
    """

    def __init__(self, decoder: JointDecoder) -> None:
        """Take the joint decoder."""
        self._decoder = decoder

    def build(
        self,
        examples: Sequence[TrainingExample],
        scores: CollectedScores,
        temperature: float,
        rulesets: Mapping[str, RulesetDefinition],
    ) -> PredictionResult:
        """The predictions frame of `examples`, whose `scores` are in the same order.

        Raises:
            TrainingDataError: There are no examples, or the scores are not one per example.
        """
        self._check(examples, scores.verdict_logits.shape[0])
        decision = self._decoder.decode(
            F.log_softmax(TemperatureScaler.apply(scores.verdict_logits, temperature), dim=-1),
            TemperatureScaler.apply_severity(scores.severity_log_probabilities, temperature),
        )
        cited = self._cited_rules(examples, scores, decision.verdicts.tolist(), rulesets)
        return self.from_decision(examples, decision, cited)

    def from_decision(
        self,
        examples: Sequence[TrainingExample],
        decision: JointDecision,
        cited_rules: Sequence[str | None],
    ) -> PredictionResult:
        """The frame of `examples` from a decision already made, in the same order.

        For a model that does not score a verdict and a severity separately (the guard reads
        one token per pair, `JointDecoder.decode_pairs`). `cited_rules` holds the rule id cited
        for each example, null where nothing is cited.

        Raises:
            TrainingDataError: There are no examples, or the decision or the rules are not one
                per example.
        """
        self._check(examples, decision.verdicts.shape[0])
        self._check(examples, len(cited_rules))
        verdicts = decision.verdicts.tolist()
        probabilities = decision.verdict_probabilities.double()
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
        columns = self._example_columns(examples) | {
            PredictionColumn.PRED_VERDICT: [VERDICTS[verdict].value for verdict in verdicts],
            PredictionColumn.PRED_SEVERITY: decision.severities.tolist(),
            PredictionColumn.PRED_RULE: list(cited_rules),
            **{
                column: probabilities[:, position].tolist()
                for position, column in enumerate(PROBABILITY_COLUMNS)
            },
        }
        frame = pl.DataFrame({name: columns[name] for name in SCHEMA}, schema=SCHEMA)
        return PredictionResult(frame=frame, off_grid_share=decision.off_grid_share)

    @staticmethod
    def _check(examples: Sequence[TrainingExample], scored: int) -> None:
        if not examples:
            message = "a fold with no test rows has nothing to predict"
            raise TrainingDataError(message)
        if len(examples) != scored:
            message = f"{len(examples)} examples but {scored} scores"
            raise TrainingDataError(message)

    @staticmethod
    def _example_columns(examples: Sequence[TrainingExample]) -> dict[str, list[object]]:
        return {
            PredictionColumn.PAIR_ID: [item.pair_id for item in examples],
            PredictionColumn.RULESET_ID: [item.ruleset_id for item in examples],
            PredictionColumn.CHANNEL_ID: [item.attributes.channel_id for item in examples],
            PredictionColumn.GOLD_VERDICT: [item.verdict.value for item in examples],
            PredictionColumn.GOLD_SEVERITY: [item.severity for item in examples],
            PredictionColumn.GOLD_RULE: [
                item.rule_ids[0] if item.rule_ids else None for item in examples
            ],
            PredictionColumn.CONTRAST_PAIR_ID: [
                item.attributes.contrast_pair_id for item in examples
            ],
            PredictionColumn.LANGUAGE: [item.attributes.language.value for item in examples],
            PredictionColumn.PLATFORM: [item.attributes.platform for item in examples],
            PredictionColumn.RULE_TYPE: [item.attributes.rule_type for item in examples],
            PredictionColumn.SPLIT: [
                HELD_OUT_SPLIT if item.ruleset_heldout else SEEN_SPLIT for item in examples
            ],
            PredictionColumn.CLUSTER_NOVELTY: [
                item.attributes.cluster_novelty for item in examples
            ],
            PredictionColumn.CONTEXT_SOURCE: [
                NO_CONTEXT if item.message.parent is None else REPLY_LINK_CONTEXT
                for item in examples
            ],
            PredictionColumn.IDENTITY_GROUP: [item.attributes.identity_group for item in examples],
            PredictionColumn.DIALECT: [item.attributes.dialect for item in examples],
        }

    @staticmethod
    def _cited_rules(
        examples: Sequence[TrainingExample],
        scores: CollectedScores,
        verdicts: Sequence[int],
        rulesets: Mapping[str, RulesetDefinition],
    ) -> list[str | None]:
        if scores.citation_slots is None:
            return [None] * len(examples)
        slots = scores.citation_slots.tolist()
        return [
            None if verdict == Verdict.V0.ordinal else rulesets[item.ruleset_id].rule_ids[slot]
            for item, slot, verdict in zip(examples, slots, verdicts, strict=True)
        ]
