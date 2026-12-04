"""Synthetic predictions of several models on a study of the D42 shape, for the evaluation report.

There are no real predictions yet, and the report must run end to end before they exist. This
makes pairs of messages and rulesets in `n_folds` outer folds (each ruleset held out in one), the
test-set predictions of each model in the frame `parse_frame` reads, the sampling table of D44,
the fold of each ruleset and the canonical cluster of each rule. No message has any text.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from banhammer.core.constants import PAIR_ID_SEPARATOR, SEVERITY_MAX, Language, Verdict
from banhammer.evaluation.constants import (
    N_VERDICTS,
    VERDICT_CODES,
    ClusterColumn,
    Column,
    Dialect,
    FoldColumn,
    IdentityGroup,
    SamplingColumn,
    Split,
)
from banhammer.evaluation.metrics import FloatArray, IntArray
from banhammer.evaluation.synthetic_settings import (
    SyntheticModel,
    SyntheticSettings,
    SyntheticSource,
)

PLATFORMS = ("discord", "reddit")
RULE_TYPES = ("harm", "spam")
LANGUAGES = tuple(Language)
REPLY_LINK = "reply_link"
NO_CONTEXT = "none"
REPLY_LINK_SHARE = 0.2
CONTRAST_PREFIX = "contrast"
CONTRAST_RULESETS = 2
CLUSTER_ID_PREFIX = "c-"
CLUSTER_DIAMETER = 0.1
CLUSTER_RESOLUTION = "auto"
CLUSTER_SIZE = "cluster_size"
DIAMETER = "diameter"
RESOLUTION = "resolution"
PARTITION_RULE_COUNT = "rule_count"
PARTITION_LANGUAGE = "language"
PARTITION_PLATFORM = "platform"
CONFIDENCE_FLOOR = 0.5
CONFIDENCE_SPAN = 1.0 - CONFIDENCE_FLOOR
OTHER_VERDICTS = N_VERDICTS - 1
LARGEST_SEVERITY_OF_VERDICT = np.array([0, 2, SEVERITY_MAX, SEVERITY_MAX])
VERDICT_NAMES = [verdict.value for verdict in Verdict]
SOURCE = "source"

FRAME_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    Column.PAIR_ID: pl.String,
    Column.RULESET_ID: pl.String,
    Column.CHANNEL_ID: pl.String,
    Column.GOLD_VERDICT: pl.String,
    Column.PRED_VERDICT: pl.String,
    Column.GOLD_SEVERITY: pl.Int64,
    Column.PRED_SEVERITY: pl.Int64,
    Column.GOLD_RULE: pl.String,
    Column.PRED_RULE: pl.String,
    Column.PROBABILITY_V0: pl.Float64,
    Column.PROBABILITY_V1: pl.Float64,
    Column.PROBABILITY_V2: pl.Float64,
    Column.PROBABILITY_V3: pl.Float64,
    Column.CONTRAST_PAIR_ID: pl.String,
    Column.LANGUAGE: pl.String,
    Column.PLATFORM: pl.String,
    Column.RULE_TYPE: pl.String,
    Column.SPLIT: pl.String,
    Column.CLUSTER_NOVELTY: pl.String,
    Column.CONTEXT_SOURCE: pl.String,
    Column.IDENTITY_GROUP: pl.String,
    Column.DIALECT: pl.String,
}
PROBABILITY_FIELDS = (
    Column.PROBABILITY_V0,
    Column.PROBABILITY_V1,
    Column.PROBABILITY_V2,
    Column.PROBABILITY_V3,
)


@dataclass(frozen=True)
class SyntheticRuleset:
    """A synthetic ruleset: its language and platform, the fold that holds it out, its rules."""

    ruleset_id: str
    language: Language
    platform: str
    fold: int
    rules: tuple[str, ...]


@dataclass(frozen=True)
class SyntheticEvaluation:
    """What the synthetic study makes: predictions by model and fold, and the side tables.

    `ruleset_partitions` and `rule_clusters` have the columns of the pairing and rules artifacts
    that the report reads, so the stage reads them from files as it does real ones.
    """

    predictions: Mapping[str, Mapping[int, pl.DataFrame]]
    sampling: pl.DataFrame
    ruleset_partitions: pl.DataFrame
    rule_clusters: pl.DataFrame


@dataclass(frozen=True)
class _Message:
    message_id: str
    channel_id: str
    fold: int
    language: Language
    source: SyntheticSource
    identity_group: str | None
    dialect: str | None
    is_contrast: bool


class SyntheticPredictions:
    """Draws a synthetic study and the predictions of each of its models.

    The gold labels of a pair follow the verdict distribution of the source of its message, so
    the mined and external sources hold the violations the random stratum lacks. Every model sees
    the same pairs and gold; it is right with its `accuracy`, and gives probabilities whose top
    value is its predicted verdict. All draws come from the generator given by the caller (H12).
    """

    def __init__(self, settings: SyntheticSettings, rng: np.random.Generator) -> None:
        """Take the size of the study and the generator every draw comes from."""
        self._settings = settings
        self._rng = rng

    def generate(self) -> SyntheticEvaluation:
        """The predictions of every model in every fold, and the tables that go with them."""
        rulesets = self._rulesets()
        gold = self._gold_pairs(rulesets)
        return SyntheticEvaluation(
            predictions={
                model.name: self._fold_frames(self._predict(gold, rulesets, model))
                for model in self._settings.models
            },
            sampling=self._sampling(gold),
            ruleset_partitions=self._partitions(rulesets),
            rule_clusters=self._clusters(rulesets),
        )

    def _rulesets(self) -> tuple[SyntheticRuleset, ...]:
        settings = self._settings
        return tuple(
            SyntheticRuleset(
                ruleset_id=f"ruleset{index:02d}",
                language=LANGUAGES[index % len(LANGUAGES)],
                platform=PLATFORMS[(index // len(LANGUAGES)) % len(PLATFORMS)],
                fold=index % settings.n_folds + 1,
                rules=tuple(
                    f"ruleset{index:02d}-rule{rule}" for rule in range(settings.rules_per_ruleset)
                ),
            )
            for index in range(settings.n_rulesets)
        )

    def _messages(self) -> list[_Message]:
        settings = self._settings
        shares = [source.share for source in settings.sources]
        return [
            self._message(fold, language, channel, index, shares)
            for fold in range(1, settings.n_folds + 1)
            for language in LANGUAGES
            for channel in range(settings.channels_per_fold)
            for index in range(settings.messages_per_channel)
        ]

    def _message(
        self, fold: int, language: Language, channel: int, index: int, shares: Sequence[float]
    ) -> _Message:
        fairness = self._rng.random() < self._settings.fairness_share
        return _Message(
            message_id=f"m{fold}-{language}-{channel}-{index}",
            channel_id=f"ch{fold}-{language}-{channel}",
            fold=fold,
            language=language,
            source=self._settings.sources[int(self._rng.choice(len(shares), p=shares))],
            identity_group=self._pick(tuple(IdentityGroup)) if fairness else None,
            dialect=self._pick(tuple(Dialect)) if fairness and language is Language.EN else None,
            is_contrast=index == 0,
        )

    def _pick(self, options: Sequence[str]) -> str:
        return str(options[int(self._rng.integers(len(options)))])

    def _gold_pairs(self, rulesets: Sequence[SyntheticRuleset]) -> pl.DataFrame:
        by_language = {
            language: [ruleset for ruleset in rulesets if ruleset.language is language]
            for language in LANGUAGES
        }
        rows = [
            self._gold_row(message, ruleset, contrast=self._is_contrast(message, rank, by_language))
            for message in self._messages()
            for rank, ruleset in enumerate(by_language[message.language])
        ]
        return pl.DataFrame(
            rows, schema={**FRAME_SCHEMA, FoldColumn.FOLD: pl.Int64, SOURCE: pl.String}
        )

    @staticmethod
    def _is_contrast(
        message: _Message, rank: int, by_language: Mapping[Language, Sequence[SyntheticRuleset]]
    ) -> bool:
        return (
            message.is_contrast
            and rank < CONTRAST_RULESETS
            and len(by_language[message.language]) >= CONTRAST_RULESETS
        )

    def _gold_row(
        self, message: _Message, ruleset: SyntheticRuleset, *, contrast: bool
    ) -> dict[str, object]:
        verdict = int(self._rng.choice(N_VERDICTS, p=message.source.verdict_probabilities))
        violation = verdict > 0
        rule = int(self._rng.integers(len(ruleset.rules)))
        reply = self._rng.random() < REPLY_LINK_SHARE
        return {
            Column.PAIR_ID: f"{ruleset.ruleset_id}{PAIR_ID_SEPARATOR}{message.message_id}",
            Column.RULESET_ID: ruleset.ruleset_id,
            Column.CHANNEL_ID: message.channel_id,
            Column.GOLD_VERDICT: VERDICT_NAMES[verdict],
            Column.GOLD_SEVERITY: (
                int(self._rng.integers(1, LARGEST_SEVERITY_OF_VERDICT[verdict] + 1))
                if violation
                else 0
            ),
            Column.GOLD_RULE: ruleset.rules[rule] if violation else None,
            Column.CONTRAST_PAIR_ID: (
                f"{CONTRAST_PREFIX}{PAIR_ID_SEPARATOR}{message.message_id}" if contrast else None
            ),
            Column.LANGUAGE: message.language.value,
            Column.PLATFORM: ruleset.platform,
            Column.RULE_TYPE: RULE_TYPES[rule % len(RULE_TYPES)] if violation else None,
            Column.SPLIT: (Split.HELD_OUT if ruleset.fold == message.fold else Split.SEEN).value,
            Column.CONTEXT_SOURCE: REPLY_LINK if reply else NO_CONTEXT,
            Column.IDENTITY_GROUP: message.identity_group,
            Column.DIALECT: message.dialect,
            FoldColumn.FOLD: message.fold,
            SOURCE: message.source.name,
        }

    def _predict(
        self, gold: pl.DataFrame, rulesets: Sequence[SyntheticRuleset], model: SyntheticModel
    ) -> pl.DataFrame:
        size = gold.height
        true = (
            gold[Column.GOLD_VERDICT].replace_strict(dict(VERDICT_CODES)).to_numpy().astype(np.intp)
        )
        right = self._rng.random(size) < model.accuracy
        wrong = (true + self._rng.integers(1, N_VERDICTS, size)) % N_VERDICTS
        pred = np.where(right, true, wrong)
        probabilities = self._probabilities(pred, model)
        return gold.with_columns(
            pl.Series(Column.PRED_VERDICT, [VERDICT_NAMES[verdict] for verdict in pred]),
            pl.Series(
                Column.PRED_SEVERITY,
                self._severities(pred, true, gold[Column.GOLD_SEVERITY].to_numpy(), model),
            ),
            pl.Series(Column.PRED_RULE, self._rules(pred, gold, rulesets, model), dtype=pl.String),
            *(
                pl.Series(field, probabilities[:, index])
                for index, field in enumerate(PROBABILITY_FIELDS)
            ),
        )

    def _severities(
        self, pred: IntArray, true: IntArray, gold: IntArray, model: SyntheticModel
    ) -> IntArray:
        drawn = self._rng.integers(1, np.maximum(LARGEST_SEVERITY_OF_VERDICT[pred], 1) + 1)
        keep = (pred == true) & (self._rng.random(pred.size) < model.accuracy)
        return np.where(pred == 0, 0, np.where(keep, gold, drawn))

    def _rules(
        self,
        pred: IntArray,
        gold: pl.DataFrame,
        rulesets: Sequence[SyntheticRuleset],
        model: SyntheticModel,
    ) -> list[str | None]:
        rules = {ruleset.ruleset_id: ruleset.rules for ruleset in rulesets}
        keep = self._rng.random(pred.size) < model.accuracy
        drawn = self._rng.integers(0, self._settings.rules_per_ruleset, pred.size)
        return [
            None
            if verdict == 0
            else (cited if cited is not None and kept else rules[ruleset][pick])
            for verdict, cited, kept, ruleset, pick in zip(
                pred,
                gold[Column.GOLD_RULE],
                keep,
                gold[Column.RULESET_ID],
                drawn,
                strict=True,
            )
        ]

    def _probabilities(self, pred: IntArray, model: SyntheticModel) -> FloatArray:
        size = pred.size
        top = CONFIDENCE_FLOOR + CONFIDENCE_SPAN * self._rng.random(size) ** model.confidence_power
        rest = self._rng.dirichlet(np.ones(OTHER_VERDICTS), size) * (1.0 - top)[:, None]
        is_top = np.eye(N_VERDICTS, dtype=np.bool_)[pred]
        probabilities = np.empty((size, N_VERDICTS))
        probabilities[is_top] = top
        probabilities[~is_top] = rest.ravel()
        return probabilities

    @staticmethod
    def _fold_frames(frame: pl.DataFrame) -> dict[int, pl.DataFrame]:
        return {
            int(fold): part.select(list(FRAME_SCHEMA))
            for (fold,), part in frame.partition_by(FoldColumn.FOLD, as_dict=True).items()
        }

    def _sampling(self, gold: pl.DataFrame) -> pl.DataFrame:
        probabilities = {
            source.name: source.inclusion_probability for source in self._settings.sources
        }
        return gold.select(
            pl.col(Column.PAIR_ID).alias(SamplingColumn.PAIR_ID),
            pl.col(SOURCE).alias(SamplingColumn.SOURCE),
            pl.col(SOURCE)
            .replace_strict(probabilities, return_dtype=pl.Float64)
            .alias(SamplingColumn.INCLUSION_PROBABILITY),
        )

    @staticmethod
    def _partitions(rulesets: Sequence[SyntheticRuleset]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                ClusterColumn.RULESET_ID: [ruleset.ruleset_id for ruleset in rulesets],
                PARTITION_LANGUAGE: [ruleset.language.value for ruleset in rulesets],
                PARTITION_PLATFORM: [ruleset.platform for ruleset in rulesets],
                PARTITION_RULE_COUNT: [len(ruleset.rules) for ruleset in rulesets],
                FoldColumn.FOLD: [ruleset.fold for ruleset in rulesets],
            }
        )

    @staticmethod
    def _clusters(rulesets: Sequence[SyntheticRuleset]) -> pl.DataFrame:
        """Every rule but the last of a ruleset shares a cluster with the rules of that index.

        The last rule of each ruleset is a cluster of its own, so held-out pairs on it are on a
        new cluster in their fold and the others are on a cluster that other folds train on.
        """
        members: dict[tuple[object, ...], list[tuple[str, str]]] = {}
        for ruleset in rulesets:
            for index, rule in enumerate(ruleset.rules):
                last = index == len(ruleset.rules) - 1
                key = (ruleset.ruleset_id, index) if last else (index,)
                members.setdefault(key, []).append((ruleset.ruleset_id, rule))
        rows = [
            {
                ClusterColumn.CLUSTER_ID: CLUSTER_ID_PREFIX + min(rule for _, rule in cluster),
                ClusterColumn.RULE_ID: rule,
                ClusterColumn.RULESET_ID: ruleset_id,
                CLUSTER_SIZE: len(cluster),
                DIAMETER: CLUSTER_DIAMETER,
                RESOLUTION: CLUSTER_RESOLUTION,
            }
            for cluster in members.values()
            for ruleset_id, rule in cluster
        ]
        return pl.DataFrame(rows).sort(ClusterColumn.RULE_ID)
