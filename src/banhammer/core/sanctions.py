"""Sanctions and sanction ladders: the schema shared by `params.yaml` and the ruleset files (D41).

The standard ladder (`policy.ladder`) and a community's own ladder (the `sanctions` block of a
ruleset file) have one shape, so both are read and checked here. Rules and policy both need it,
and neither may import the other, hence `core`.
"""

import re
from collections.abc import Sequence
from datetime import timedelta
from itertools import pairwise
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from banhammer.core.constants import (
    KINDS_WITHOUT_DURATION,
    MAX_PRIOR_BANDS,
    MAX_TIMEOUT,
    SANCTION_DURATION_PATTERN,
    SanctionKind,
    Verdict,
)
from banhammer.core.settings import SettingsModel
from banhammer.core.text import clip

DURATION_EXAMPLE = "PT10M, PT1H or P3D"
_DURATION = re.compile(SANCTION_DURATION_PATTERN)
SanctionOrder = tuple[int, timedelta]


class Sanction(BaseModel):
    """One sanction: a content action, a ban, or a timeout of a given length.

    It is written as one word in YAML: `content_action`, `ban`, or an ISO-8601 duration for a
    timeout. Durations use days, hours, minutes and seconds, written in ASCII digits, with at
    most four digits each (`PT10M`, `PT1H`, `P3D`, `P1DT12H`), and must be longer than zero and
    at most `MAX_TIMEOUT` (28 days, the longest timeout Discord allows); a longer exclusion is a
    ban. Weeks, months and years are left out because they are not fixed lengths. The long form
    `{"kind": "timeout", "duration": ...}` is read by the same rules: its duration is an ISO-8601
    string or a `timedelta`, never a number. `order_key` is the order of severity: a content
    action, then timeouts by length, then a ban.

    Raises:
        ValueError: The text is neither of the two words nor a duration, or the duration is
            missing from a timeout, present on another kind, not positive or over the maximum.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SanctionKind
    duration: timedelta | None = None

    @model_validator(mode="before")
    @classmethod
    def _read_the_one_word_form(cls, data: object) -> object:
        if isinstance(data, Sanction):
            return data
        if isinstance(data, dict):
            return _with_checked_duration(data)
        return _fields_of(data)

    @model_validator(mode="after")
    def _duration_belongs_to_timeouts_and_is_positive(self) -> Self:
        if self.kind in KINDS_WITHOUT_DURATION:
            if self.duration is not None:
                message = f"a {self.kind} has no duration"
                raise ValueError(message)
        elif self.duration is None or self.duration <= timedelta(0):
            message = "a timeout needs a duration longer than zero"
            raise ValueError(message)
        elif self.duration > MAX_TIMEOUT:
            message = f"a timeout is at most {MAX_TIMEOUT.days} days; write a longer one as ban"
            raise ValueError(message)
        return self

    @property
    def is_sanction(self) -> bool:
        """Whether this is a sanction on the user: a timeout or a ban, not a content action."""
        return self.kind is not SanctionKind.CONTENT_ACTION

    @property
    def order_key(self) -> SanctionOrder:
        """The key that orders sanctions from the mildest to the strictest."""
        return self.kind.rank, self.duration or timedelta(0)


class SanctionLadderSpec(SettingsModel):
    """A sanction ladder: the sanction of a V2 verdict by severity and prior violations (D8, D41).

    `prior_band_floors` are the lowest prior-violation counts of the bands, so band `i` holds the
    counts from `prior_band_floors[i]` up to the next floor. `timeouts` has one row per severity
    a V2 verdict admits, with one cell per band; a cell is a timeout, a ban or a content action.
    A ladder that gives a milder sanction for a higher severity or a higher band is refused when
    it is read, so monotonicity (D8) holds for every ladder the engine can be built with.
    """

    prior_band_floors: Annotated[tuple[int, ...], Field(min_length=1, max_length=MAX_PRIOR_BANDS)]
    timeouts: dict[int, tuple[Sanction, ...]]
    """Severity to one cell per band; despite the name a cell may be `ban` or `content_action`."""

    @field_validator("prior_band_floors")
    @classmethod
    def _floors_start_at_zero_and_rise(cls, floors: tuple[int, ...]) -> tuple[int, ...]:
        if floors[0] != 0:
            message = "the first band must start at 0 prior violations"
            raise ValueError(message)
        if any(low >= high for low, high in pairwise(floors)):
            message = "band floors must be strictly increasing"
            raise ValueError(message)
        return floors

    @model_validator(mode="after")
    def _table_is_complete_and_monotone(self) -> Self:
        severities = sorted(Verdict.V2.valid_severities)
        if sorted(self.timeouts) != severities:
            message = f"timeouts need exactly the rows for severities {severities}"
            raise ValueError(message)
        bands = len(self.prior_band_floors)
        rows = [self.timeouts[severity] for severity in severities]
        if any(len(row) != bands for row in rows):
            message = f"every timeouts row needs one cell for each of the {bands} bands"
            raise ValueError(message)
        orders = [[cell.order_key for cell in row] for row in rows]
        if not _is_non_decreasing_in_both_directions(orders):
            message = "timeouts must be monotone: never milder for a higher severity or band (D8)"
            raise ValueError(message)
        return self


def _fields_of(text: object) -> dict[str, object]:
    if isinstance(text, str) and text in {kind.value for kind in KINDS_WITHOUT_DURATION}:
        return {"kind": text}
    duration = _read_duration(text)
    if duration is None:
        message = (
            f"sanction {clip(text)} must be 'content_action', 'ban' or an ISO-8601 duration "
            f"such as {DURATION_EXAMPLE}"
        )
        raise ValueError(message)
    return {"kind": SanctionKind.TIMEOUT, "duration": duration}


def _with_checked_duration(fields: dict[Any, Any]) -> dict[Any, Any]:
    duration = fields.get("duration")
    if duration is None or isinstance(duration, timedelta):
        return fields
    checked = _read_duration(duration)
    if checked is None:
        message = (
            f"duration {clip(duration)} must be an ISO-8601 duration such as {DURATION_EXAMPLE}"
        )
        raise ValueError(message)
    return fields | {"duration": checked}


def _read_duration(text: object) -> timedelta | None:
    match = _DURATION.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        return None
    return timedelta(**{unit: int(count) for unit, count in match.groupdict(default="0").items()})


def _is_non_decreasing_in_both_directions(orders: Sequence[Sequence[SanctionOrder]]) -> bool:
    across_bands = all(left <= right for row in orders for left, right in pairwise(row))
    across_severities = all(
        below <= above
        for lower, upper in pairwise(orders)
        for below, above in zip(lower, upper, strict=True)
    )
    return across_bands and across_severities
