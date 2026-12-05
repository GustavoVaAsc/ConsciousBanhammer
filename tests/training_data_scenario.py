import datetime
from collections.abc import Mapping

import numpy as np
import polars as pl
from numpy.typing import NDArray

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import (
    MinorPairScreen,
    PairLabel,
    StepBFailure,
    labels_frame,
    pass_label,
)
from banhammer.rules import Ruleset
from banhammer.training_data import BuildInputs, TrainingDataBuilder, TrainingDataSettings
from pairing_frames import role_rows
from rule_corpus_builders import make_ruleset
from stepb_double import provenance

RULESET_FOLDS = {"alpha": 1, "beta": 2, "gamma": 3}
MESSAGE_INDEXES = (0, 1)
HIT_INDEX = 1
PARENT_INDEX = 0
RULES = 3
PARENT_TEXT = "<parent of the hit message>"


MESSAGE_PREFIX = "discord:0123456789abcdef:"


def message_id(fold: int, index: int) -> str:
    return f"{MESSAGE_PREFIX}{fold}{index}"


def pair_id(ruleset_id: str, fold: int, index: int) -> str:
    return f"{ruleset_id}|{message_id(fold, index)}"


def rule_id(ruleset_id: str, number: int) -> str:
    return f"{ruleset_id}-{number:02d}"


def rulesets() -> tuple[Ruleset, ...]:
    return tuple(
        make_ruleset(
            ruleset_id,
            [(rule_id(ruleset_id, n), f"<{ruleset_id} rule {n}>") for n in range(1, RULES + 1)],
            platform="reddit" if ruleset_id != "gamma" else "discord",
        )
        for ruleset_id in RULESET_FOLDS
    )


def pairs_frame() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for ruleset_id, ruleset_fold in RULESET_FOLDS.items():
        for fold in RULESET_FOLDS.values():
            for index in MESSAGE_INDEXES:
                for row in role_rows(ruleset_id, message_id(fold, index), "en", ruleset_fold, fold):
                    replying = index == HIT_INDEX
                    parent_id = message_id(fold, PARENT_INDEX)
                    rows.append(
                        {
                            **row,
                            "parent_message_id": parent_id if replying else None,
                            "parent_text": PARENT_TEXT if replying else None,
                        }
                    )
    return pl.DataFrame(
        rows, schema_overrides={"parent_message_id": pl.String, "parent_text": pl.String}
    )


def sampling_frame() -> pl.DataFrame:
    rows = [
        {
            "pair_id": pair_id(ruleset_id, fold, index),
            "source": "mined" if fold == max(RULESET_FOLDS.values()) else "random",
            "inclusion_probability": 0.5 if fold == max(RULESET_FOLDS.values()) else 0.25,
        }
        for ruleset_id in RULESET_FOLDS
        for fold in RULESET_FOLDS.values()
        for index in MESSAGE_INDEXES
    ]
    return pl.DataFrame(rows)


def messages_frame() -> pl.DataFrame:
    ids = [message_id(fold, index) for fold in RULESET_FOLDS.values() for index in MESSAGE_INDEXES]
    return pl.DataFrame({"message_id": ids, "text": [f"<text of {value}>" for value in ids]})


def channels_frame() -> pl.DataFrame:
    rows = [
        {"message_id": message_id(fold, index), "channel_id": f"channel-{fold}"}
        for fold in RULESET_FOLDS.values()
        for index in MESSAGE_INDEXES
    ]
    return pl.DataFrame(rows)


def lead_label(pair: str, verdict: Verdict, severity: int, rules: tuple[str, ...]) -> PairLabel:
    return PairLabel(
        pair_id=pair,
        hit_rule_ids=rules,
        verdict=verdict,
        severity=severity,
        rule_ids=rules,
        lead_failure=None,
        second_verdict=verdict,
        second_severity=severity,
        second_rule_ids=rules,
        second_failure=None,
        agree=True,
    )


def failed_lead_label(pair: str, rules: tuple[str, ...]) -> PairLabel:
    return PairLabel(
        pair_id=pair,
        hit_rule_ids=rules,
        verdict=None,
        severity=None,
        rule_ids=None,
        lead_failure=StepBFailure.REFUSED,
        second_verdict=Verdict.V1,
        second_severity=1,
        second_rule_ids=rules,
        second_failure=None,
        agree=None,
    )


def default_labels() -> dict[str, PairLabel]:
    labels: dict[str, PairLabel] = {}
    for ruleset_id in RULESET_FOLDS:
        for fold in RULESET_FOLDS.values():
            for index in MESSAGE_INDEXES:
                pair = pair_id(ruleset_id, fold, index)
                if index == HIT_INDEX:
                    labels[pair] = lead_label(pair, Verdict.V1, 1, (rule_id(ruleset_id, 1),))
                else:
                    labels[pair] = pass_label(pair)
    return labels


def labels_of(labels: Mapping[str, PairLabel]) -> pl.DataFrame:
    return labels_frame(list(labels.values()), provenance())


def human_label(
    pair: str,
    verdict: Verdict | None,
    severity: int | None = None,
    rules: tuple[str, ...] = (),
) -> HumanVerdictLabel:
    return HumanVerdictLabel(
        pair_id=pair,
        verdict=verdict,
        severity=severity,
        rule_ids=rules,
        discretion_used=False,
        skipped=verdict is None,
        labelled_at=datetime.datetime(2026, 12, 4, tzinfo=datetime.UTC),
        annotator="owner",
    )


def build_inputs(
    *,
    labels: Mapping[str, PairLabel] | None = None,
    human: Mapping[str, HumanVerdictLabel] | None = None,
    dev_pair_ids: frozenset[str] = frozenset(),
) -> BuildInputs:
    return BuildInputs(
        pairs=pairs_frame(),
        sampling=sampling_frame(),
        messages=messages_frame(),
        channels=channels_frame(),
        rulesets=rulesets(),
        labels=labels_of(default_labels() if labels is None else labels),
        human={} if human is None else human,
        dev_pair_ids=dev_pair_ids,
    )


SETTINGS = TrainingDataSettings(max_unlabelled_fraction=0.1)


class FlagByText:
    def __init__(self, *flagged: str) -> None:
        self.flagged = set(flagged)

    def flags(self, texts: list[str]) -> NDArray[np.bool_]:
        return np.asarray([text in self.flagged for text in texts], dtype=bool)


def make_builder(
    settings: TrainingDataSettings = SETTINGS, guard: FlagByText | None = None
) -> TrainingDataBuilder:
    return TrainingDataBuilder(settings, MinorPairScreen(FlagByText() if guard is None else guard))
