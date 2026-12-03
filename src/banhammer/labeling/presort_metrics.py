"""The metrics file of the presort: the parameters, the counts and the validation (no rule text)."""

from pydantic import BaseModel, ConfigDict, Field

from banhammer.labeling.settings import JudgeCallSettings, JudgeModelSettings, PresortSettings


class RankingQuality(BaseModel):
    """How well one score ranks the accepted pairs above the rejected ones.

    `roc_auc` is the chance that a random accepted pair scores above a random rejected one (0.5
    is chance) and `average_precision` the area under the precision-recall curve (the share of
    accepted pairs is the chance level). Either is null when the labels hold only one class.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    roc_auc: float | None
    average_precision: float | None


class ThresholdOutcome(BaseModel):
    """What rejecting every pair that scores under `threshold` would have done.

    `accepted_lost` and `recall_of_accepted` count the accepted decisions that would be rejected.
    `decided_removed_share` is the share of the validated decisions under the threshold, and
    `queue_removed_share` the share of the current queue under it: the saving, as the reviewer
    would see it. A share or recall is null when its denominator is empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold: float
    accepted_lost: int = Field(ge=0)
    recall_of_accepted: float | None
    decided_removed_share: float | None
    queue_removed_share: float | None


class PopulationMetrics(BaseModel):
    """The validation on one set of decided pairs.

    `rankings` maps a score name to its quality: `p_same_min` and `p_same_mean` for the judge
    and, where the pairs are still candidate pairs, `cosine` and `nli_min` (the lower of the two
    entailment probabilities) of the earlier stage. `thresholds` is for the score the queue is
    sorted by.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pairs: int = Field(ge=0)
    accepted: int = Field(ge=0)
    rankings: dict[str, RankingQuality]
    thresholds: tuple[ThresholdOutcome, ...]


class PresortProvenance(BaseModel):
    """The parameters a run was made with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge: JudgeModelSettings
    labeling: JudgeCallSettings
    presort: PresortSettings


class PresortMetrics(PresortProvenance):
    """What a run did and how the score validates on the earlier decisions.

    `all_decided` is every decision of the reviewer. `in_candidates` is those whose pair is still
    a candidate pair (above the cosine floor), the ones that look like the current queue; it is
    null when none is. `cache_calls_total` is what the call cache holds for this model, commit and
    prompt version, which is what the budget counts, and `calls_this_run` what this run added.
    `queue_unscored` and `decided_unscored` are the pairs left unscored (refused, or with an
    unreadable answer): the first have null scores and are sorted last, and a pair counts as
    never removed by a threshold; the second are left out of the validation.
    """

    prompt_version: str
    queue_pairs: int = Field(ge=0)
    queue_unscored: int = Field(ge=0)
    decided_pairs: int = Field(ge=0)
    decided_unscored: int = Field(ge=0)
    cache_calls_total: float
    calls_this_run: float
    transient_failures_this_run: int
    all_decided: PopulationMetrics
    in_candidates: PopulationMetrics | None
