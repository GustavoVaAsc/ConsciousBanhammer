"""Records of the pilot export: what the annotator sees, the hidden stratum key and the report."""

from pydantic import BaseModel, ConfigDict, Field

from banhammer.core.constants import Verdict
from banhammer.messages import EnrichmentSource


class PilotRecord(BaseModel):
    """Base of the pilot records: frozen, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class PilotRule(PilotRecord):
    """A rule as the annotator reads it: the fields of the ruleset, never a judge's reading."""

    rule_id: str
    text: str
    scope: str | None
    exceptions: str | None
    sanction_hint: str | None
    discretion_flag: bool


class PilotItem(PilotRecord):
    """One pilot item as the annotator sees it: no verdict, no confidence, nothing of the judge.

    The file of these records holds message text, so it is private data kept out of git (H14).
    `invocation` is the bot prefix and command word cut off `message` (D39), shown to the
    annotator apart from it; it is null when nothing was cut.
    """

    pair_id: str
    ruleset_id: str
    rules: tuple[PilotRule, ...]
    parent: str | None
    message: str
    invocation: str | None = None


class PilotStratum(PilotRecord):
    """The hidden key of a pilot item: the Stage-1 verdict it was drawn under. Ids only.

    `source` and `inclusion_probability` are the pair's row of `pair_sampling.parquet` (D44): the
    stratum of the enriched pool the pair comes from and the probability that the pool design
    drew it, whose inverse is its weight in an evaluation. The probability is that of the pool,
    not of the draw of the pilot, which is by verdict class. Neither is ever shown to the
    annotator, since a source such as `mined` says what the message was picked for.
    """

    pair_id: str
    stratum: Verdict
    source: EnrichmentSource
    inclusion_probability: float = Field(gt=0, le=1)


class PilotDevId(PilotRecord):
    """A pair of the held-back dev set for the later judge pilot. Ids only."""

    pair_id: str


class PilotClassReport(PilotRecord):
    """What the draw did for one Stage-1 verdict class.

    `available` is the pairs the Stage-1 judge gave this verdict. `pilot_short` and `dev_short`
    are true when the pilot or the dev set holds fewer than `pilot.min_per_class` of the class,
    which happens only when the class has too few pairs left.
    """

    verdict: Verdict
    available: int
    pilot: int
    dev: int
    pilot_short: bool
    dev_short: bool


class PilotReport(PilotRecord):
    """The counts of the draw, never an id or a text.

    `unanswered_excluded` is the pairs Stage 1 gave no verdict (the judge refused or failed
    them): they have no stratum, so they are left out of the pilot and of the dev set.
    `owner_dev_excluded` is the labelled pairs left out because the owner's dev draw took them.
    `minor_excluded` is the other labelled pairs left out because the minors guard flags their
    message or parent; the draw takes its replacements from the same Stage-1 verdict class.
    `training_only_excluded` is the labelled pairs of training-only messages (D44), which are
    never tested and so never an item of the pilot or of its dev set.
    """

    pilot: int
    dev: int
    unanswered_excluded: int
    owner_dev_excluded: int
    minor_excluded: int
    training_only_excluded: int
    classes: tuple[PilotClassReport, ...]
