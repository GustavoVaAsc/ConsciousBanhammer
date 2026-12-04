"""Synthetic evaluation data for one study design: held-out, seen and contrast pairs."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from banhammer.evaluation.constants import (
    CONTRAST_PAIR_SIZE,
    FLAT_CONTRAST_ACCURACY,
    FLAT_SYSTEM,
    LLAMA_GUARD_SYSTEM,
    MISSING_CODE,
    MODEL_SYSTEM,
    N_VERDICTS,
    SYNTHETIC_GOLD_VERDICT,
    SYNTHETIC_WRONG_VERDICT,
)
from banhammer.evaluation.evaluation_data import EvaluationData, MetricInputs
from banhammer.evaluation.metrics import BoolArray, IntArray
from banhammer.evaluation.power_outcomes import ClusteredOutcomes, PairClusters
from banhammer.evaluation.power_settings import EffectSizes, Stratum, StudyDesign


@dataclass(frozen=True)
class _Rows:
    """Where each row of a system's frame lies: its clusters and its resampling unit."""

    ruleset_codes: IntArray
    channel_codes: IntArray
    unit_codes: IntArray
    is_contrast: bool


class SyntheticStudy:
    """Builds the `EvaluationData` of the systems of a study from the hierarchical outcome model.

    Every pair has gold verdict 0 and a system's prediction is 0 where it is right and 1 where it
    is wrong, which is all the accuracy and contrast-pair accuracy of the bootstrap read. Systems
    share the pairs, the clusters and the correlated difficulty, so they can be compared on the
    same draws.
    """

    def __init__(self, effects: EffectSizes, outcomes: ClusteredOutcomes) -> None:
        """Take the true accuracies and the model of how outcomes cluster."""
        self._effects = effects
        self._outcomes = outcomes

    def held_out(self, design: StudyDesign, rng: np.random.Generator) -> dict[str, EvaluationData]:
        """The model, the flat baseline and Llama Guard on the held-out pairs."""
        accuracies = {
            MODEL_SYSTEM: self._effects.heldout_accuracy,
            FLAT_SYSTEM: self._effects.heldout_accuracy - self._effects.gain_over_flat,
            LLAMA_GUARD_SYSTEM: self._effects.heldout_accuracy
            - self._effects.gain_over_llama_guard,
        }
        return self._ordinary(accuracies, design, rng, held_out=True)

    def seen(self, design: StudyDesign, rng: np.random.Generator) -> dict[str, EvaluationData]:
        """The model on the seen pairs."""
        accuracies = {MODEL_SYSTEM: self._effects.seen_accuracy}
        return self._ordinary(accuracies, design, rng, held_out=False)

    def contrast(self, design: StudyDesign, rng: np.random.Generator) -> dict[str, EvaluationData]:
        """The model, the flat baseline and Llama Guard on the contrast pairs.

        A contrast pair is solved when both of its verdicts are right, so the accuracies drawn are
        the shares of pairs solved. The flat baseline solves none (proposal 7.3).
        """
        n_pairs = design.contrast_pairs
        channels = np.arange(n_pairs) // design.pairs_per_channel
        solved = self._outcomes.correct(
            {
                MODEL_SYSTEM: self._effects.contrast_accuracy,
                LLAMA_GUARD_SYSTEM: self._effects.llama_guard_contrast_accuracy,
            },
            PairClusters(None, channels),
            rng,
        )
        solved[FLAT_SYSTEM] = np.arange(n_pairs) < FLAT_CONTRAST_ACCURACY * n_pairs
        layout = _Rows(
            ruleset_codes=np.zeros(n_pairs * CONTRAST_PAIR_SIZE, dtype=np.intp),
            channel_codes=np.repeat(channels, CONTRAST_PAIR_SIZE),
            unit_codes=np.repeat(np.arange(n_pairs), CONTRAST_PAIR_SIZE),
            is_contrast=True,
        )
        return {
            system: self._assemble(
                layout,
                self._contrast_predictions(solved_pairs),
                np.repeat(solved_pairs, CONTRAST_PAIR_SIZE),
            )
            for system, solved_pairs in solved.items()
        }

    def _ordinary(
        self,
        accuracies: Mapping[str, float],
        design: StudyDesign,
        rng: np.random.Generator,
        *,
        held_out: bool,
    ) -> dict[str, EvaluationData]:
        if design.outer_folds is None:
            stratum = design.held_out_stratum if held_out else design.seen_stratum
            rulesets, channels = self._nested_layout(stratum, design)
        else:
            rulesets, channels = self._shared_layout(design, rng, held_out=held_out)
        right = self._outcomes.correct(dict(accuracies), PairClusters(rulesets, channels), rng)
        layout = _Rows(rulesets, channels, np.arange(rulesets.size), is_contrast=False)
        unsolved = np.zeros(rulesets.size, dtype=np.bool_)
        return {
            system: self._assemble(layout, self._predictions(correct), unsolved)
            for system, correct in right.items()
        }

    @staticmethod
    def _nested_layout(stratum: Stratum, design: StudyDesign) -> tuple[IntArray, IntArray]:
        """Hold-out: every ruleset has channels of its own, in which its pairs are spread."""
        per_ruleset = stratum.pairs_per_ruleset
        channels_per_ruleset = -(-per_ruleset // design.pairs_per_channel)
        rulesets = np.repeat(np.arange(stratum.rulesets), per_ruleset)
        position = np.tile(np.arange(per_ruleset), stratum.rulesets)
        return rulesets, rulesets * channels_per_ruleset + position // design.pairs_per_channel

    @staticmethod
    def _shared_layout(
        design: StudyDesign, rng: np.random.Generator, *, held_out: bool
    ) -> tuple[IntArray, IntArray]:
        """Cross-validation: the channels of a fold are shared by the pairs of all rulesets.

        Each ruleset is held out in one fold (dealt round-robin). Its held-out pairs lie in the
        channels of that fold and its seen pairs in those of the other folds, where they meet
        the pairs of every other ruleset: a fold has as many channels as its test pairs fill at
        `pairs_per_channel`, and a pair lies in one of them uniformly at random.
        """
        folds = int(design.outer_folds or 0)
        quota = np.full((design.heldout_rulesets, folds), design.pairs_per_other_fold)
        own_fold = np.arange(design.heldout_rulesets) % folds
        quota[np.arange(design.heldout_rulesets), own_fold] = design.held_out_pairs_per_ruleset
        n_channels = -(-quota.sum(axis=0) // design.pairs_per_channel)
        wanted = quota.copy()
        in_own_fold = np.zeros_like(quota, dtype=np.bool_)
        in_own_fold[np.arange(design.heldout_rulesets), own_fold] = True
        wanted[in_own_fold != held_out] = 0
        counts = wanted.ravel()
        rulesets = np.repeat(np.repeat(np.arange(design.heldout_rulesets), folds), counts)
        pair_fold = np.repeat(np.tile(np.arange(folds), design.heldout_rulesets), counts)
        offsets = np.cumsum(n_channels) - n_channels
        channels = offsets[pair_fold] + rng.integers(0, n_channels[pair_fold])
        return rulesets, channels

    @staticmethod
    def _predictions(correct: BoolArray) -> IntArray:
        return np.where(correct, SYNTHETIC_GOLD_VERDICT, SYNTHETIC_WRONG_VERDICT)

    @classmethod
    def _contrast_predictions(cls, solved: BoolArray) -> IntArray:
        predictions = np.full(
            solved.size * CONTRAST_PAIR_SIZE, SYNTHETIC_GOLD_VERDICT, dtype=np.intp
        )
        predictions[::CONTRAST_PAIR_SIZE] = cls._predictions(solved)
        return predictions

    @staticmethod
    def _assemble(rows: _Rows, predictions: IntArray, contrast_solved: BoolArray) -> EvaluationData:
        n_rows = predictions.size
        zeros = np.zeros(n_rows, dtype=np.intp)
        no = np.zeros(n_rows, dtype=np.bool_)
        inputs = MetricInputs(
            true_verdict=np.full(n_rows, SYNTHETIC_GOLD_VERDICT, dtype=np.intp),
            pred_verdict=predictions.astype(np.intp),
            true_severity=zeros,
            pred_severity=zeros,
            severity_scored=no,
            citation_scored=no,
            citation_correct=no,
            probabilities=np.zeros((n_rows, N_VERDICTS)),
            probability_scored=no,
            contrast_member=np.full(n_rows, rows.is_contrast),
            contrast_solved=contrast_solved,
            identity_group=np.full(n_rows, MISSING_CODE, dtype=np.intp),
            dialect_group=np.full(n_rows, MISSING_CODE, dtype=np.intp),
            weights=np.ones(n_rows),
        )
        return EvaluationData(
            pair_ids=np.arange(n_rows).astype(object),
            ruleset_codes=rows.ruleset_codes,
            channel_codes=rows.channel_codes,
            unit_codes=rows.unit_codes,
            gold_rules=np.full(n_rows, None, dtype=object),
            attributes={},
            inputs=inputs,
        )
