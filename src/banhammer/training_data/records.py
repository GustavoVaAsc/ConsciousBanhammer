"""Records of the training-data build: an extra example, and the report of one build.

The report holds ids-free counts only, so it is safe to log and to track as a DVC metrics file
(H12). The extra example holds message text and never reaches a log.
"""

from pydantic import BaseModel, ConfigDict, Field

from banhammer.core.constants import EXAMPLE_ID_PATTERN, Language, Verdict
from banhammer.models import MessageText


class TrainingDataRecord(BaseModel):
    """Base of the records of this subpackage: frozen, no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ExtraExample(TrainingDataRecord):
    """A labelled example from outside the pool, to be trained on and never validated or tested.

    It names one ruleset and carries its message and label; the build gives it a training row in
    every fold that does not hold that ruleset out, in a channel of its own, so it is never a
    test row and never shares a channel with a pool message. `example_id` is unique among the
    extras and builds the pair id. The label is checked when the row is built, as for any other
    example (the valid grid of D7, V0 citing no rule, any other verdict at least one).
    """

    example_id: str = Field(pattern=EXAMPLE_ID_PATTERN)
    ruleset_id: str = Field(min_length=1)
    language: Language
    message: MessageText
    verdict: Verdict
    severity: int
    rule_ids: tuple[str, ...]


class LeftOutCount(TrainingDataRecord):
    """How many pairs, and how many rows of the long pairs table, a reason left out."""

    pairs: int = Field(ge=0)
    rows: int = Field(ge=0)


class TrainingDataReport(TrainingDataRecord):
    """What one build wrote and what it left out, by verdict, fold, role, source and reason.

    Rows are the lines of `training_examples.jsonl`: one per (pair, fold). `rows_by_source` counts
    the stratum of the sampling design of the pool (`random`, `mined`, an external set) and
    `synthetic` for the extra examples; `rows_by_label_origin` says who gave the label. The key
    of `verdicts_by_fold_and_role` is `<fold>/<role>`. `human_disagreements` counts the pairs
    whose owner label has another verdict than the lead's label (a pair with no lead label is
    not counted), and `human_labels_without_pair` the owner labels that name no pair of the pool.
    `synthetic_examples` counts the extra examples that became training rows and
    `synthetic_minor_excluded` those the minors guard flagged, which are never in the data.
    `unlabelled_fraction` is the share of the pairs the minors guard did not flag that ended with
    no label (`lead_failed`); the build stops above `training_data.max_unlabelled_fraction`.
    """

    pairs: int = Field(ge=0)
    rows: int = Field(ge=0)
    rows_by_verdict: dict[str, int]
    rows_by_fold: dict[str, int]
    rows_by_role: dict[str, int]
    rows_by_source: dict[str, int]
    rows_by_label_origin: dict[str, int]
    verdicts_by_fold_and_role: dict[str, dict[str, int]]
    left_out: dict[str, LeftOutCount]
    unlabelled_fraction: float = Field(ge=0, le=1)
    dev_pairs: int = Field(ge=0)
    human_labelled_pairs: int = Field(ge=0)
    human_disagreements: int = Field(ge=0)
    human_labels_without_pair: int = Field(ge=0)
    synthetic_examples: int = Field(ge=0)
    synthetic_minor_excluded: int = Field(ge=0)
