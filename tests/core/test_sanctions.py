from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from banhammer.core.constants import CLIP_LIMIT, MAX_PRIOR_BANDS, MAX_TIMEOUT, SanctionKind
from banhammer.core.sanctions import Sanction, SanctionLadderSpec

CONTENT = Sanction.model_validate("content_action")
BAN = Sanction.model_validate("ban")


def timeout(text: str) -> Sanction:
    return Sanction.model_validate(text)


def standard_fields() -> dict[str, Any]:
    return {
        "prior_band_floors": (0, 1, 3),
        "timeouts": {
            1: ("PT10M", "PT1H", "P1D"),
            2: ("PT1H", "P1D", "P7D"),
            3: ("P1D", "P7D", "P7D"),
        },
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PT10M", timedelta(minutes=10)),
        ("PT1H", timedelta(hours=1)),
        ("P3D", timedelta(days=3)),
        ("P1DT12H", timedelta(days=1, hours=12)),
        ("PT90S", timedelta(seconds=90)),
        ("PT1H30M", timedelta(hours=1, minutes=30)),
    ],
)
def test_an_iso_8601_duration_is_a_timeout_of_that_length(text: str, expected: timedelta) -> None:
    sanction = timeout(text)
    assert (sanction.kind, sanction.duration) == (SanctionKind.TIMEOUT, expected)


def test_equal_lengths_written_differently_are_the_same_sanction() -> None:
    assert timeout("PT24H") == timeout("P1D")


@pytest.mark.parametrize(
    ("text", "kind"), [("ban", SanctionKind.BAN), ("content_action", SanctionKind.CONTENT_ACTION)]
)
def test_ban_and_content_action_have_no_duration(text: str, kind: SanctionKind) -> None:
    sanction = Sanction.model_validate(text)
    assert (sanction.kind, sanction.duration) == (kind, None)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "timeout",
        "10 minutes",
        "10",
        "PT",
        "P",
        "PT0S",
        "P0D",
        "-PT10M",
        "PT-5M",
        "PT1.5H",
        "P1W",
        "P1M",
        "P1Y",
        "pt10m",
        "PT10M ",
        "PT99999999H",
        "P\u0661D",
        "P\uff11D",
        "PT\u0661\u0662M",
        "P1DT",
        "P1DTM",
        "PT1",
        "PT5MT5M",
        "no_action",
        "human_review",
        "remove_and_point_to_help",
        "Ban",
    ],
)
def test_a_cell_that_is_neither_a_duration_nor_a_kind_is_rejected(text: str) -> None:
    with pytest.raises(ValidationError, match="duration"):
        Sanction.model_validate(text)


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "timeout"},
        {"kind": "timeout", "duration": timedelta(0)},
        {"kind": "timeout", "duration": timedelta(minutes=-1)},
        {"kind": "ban", "duration": timedelta(days=1)},
        {"kind": "content_action", "duration": timedelta(days=1)},
        {"kind": "ban", "note": "x"},
    ],
)
def test_a_sanction_needs_a_positive_duration_exactly_when_it_is_a_timeout(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        Sanction.model_validate(fields)


def test_a_sanction_is_frozen() -> None:
    with pytest.raises(ValidationError):
        BAN.kind = SanctionKind.TIMEOUT  # type: ignore[misc]


def test_only_timeouts_and_bans_are_sanctions_on_the_user() -> None:
    assert not CONTENT.is_sanction
    assert timeout("PT1M").is_sanction
    assert BAN.is_sanction


def test_the_order_is_content_action_then_timeouts_by_length_then_ban() -> None:
    ordered = [CONTENT, timeout("PT1M"), timeout("PT1H"), timeout("P3D"), timeout("P28D"), BAN]
    scrambled = [ordered[index] for index in (3, 5, 1, 0, 4, 2)]
    assert sorted(scrambled, key=lambda s: s.order_key) == ordered


def test_the_standard_shape_is_a_valid_ladder() -> None:
    spec = SanctionLadderSpec.model_validate(standard_fields())
    assert spec.prior_band_floors == (0, 1, 3)
    assert spec.timeouts[3][1] == timeout("P7D")


def test_a_ladder_may_hold_content_actions_timeouts_and_bans() -> None:
    fields = standard_fields() | {
        "timeouts": {
            1: ("content_action", "PT10M", "P3D"),
            2: ("PT10M", "P3D", "ban"),
            3: ("P3D", "ban", "ban"),
        }
    }
    assert SanctionLadderSpec.model_validate(fields).timeouts[3][2] == BAN


@pytest.mark.parametrize(
    "overrides",
    [
        {"prior_band_floors": ()},
        {
            "prior_band_floors": (1, 3),
            "timeouts": {1: ("PT1M",) * 2, 2: ("PT1H",) * 2, 3: ("P1D",) * 2},
        },
        {"prior_band_floors": (0, 3, 3)},
        {"prior_band_floors": (0, 3, 1)},
        {"timeouts": {1: ("PT1M",) * 3, 2: ("PT1H",) * 3}},
        {"timeouts": {0: ("PT1M",) * 3, 1: ("PT1M",) * 3, 2: ("PT1H",) * 3, 3: ("P1D",) * 3}},
        {"timeouts": {1: ("PT1M",) * 2, 2: ("PT1H",) * 3, 3: ("P1D",) * 3}},
        {"timeouts": {1: ("PT1M", "PT1H", "no_action"), 2: ("PT1H",) * 3, 3: ("P1D",) * 3}},
    ],
    ids=[
        "no bands",
        "first floor not zero",
        "repeated floor",
        "floors descending",
        "severity 3 missing",
        "severity 0 present",
        "row shorter than the bands",
        "no_action cell",
    ],
)
def test_a_malformed_ladder_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SanctionLadderSpec.model_validate(standard_fields() | overrides)


@pytest.mark.parametrize("name", ["human_review", "remove_and_point_to_help"])
def test_a_ladder_cannot_name_an_action_the_engine_keeps(name: str) -> None:
    fields = standard_fields()
    fields["timeouts"][2] = ("PT1H", name, "P7D")
    with pytest.raises(ValidationError, match="duration"):
        SanctionLadderSpec.model_validate(fields)


@pytest.mark.parametrize(
    "timeouts",
    [
        {1: ("PT10M", "PT1H", "P1D"), 2: ("PT10M", "PT10M", "P7D"), 3: ("P1D", "P7D", "P7D")},
        {1: ("PT10M", "P1D", "PT1H"), 2: ("PT1H", "P1D", "P7D"), 3: ("P1D", "P7D", "P7D")},
        {1: ("PT10M", "PT1H", "P1D"), 2: ("PT1H", "P1D", "ban"), 3: ("P1D", "P7D", "P7D")},
        {1: ("PT10M", "ban", "ban"), 2: ("PT1H", "P1D", "P7D"), 3: ("P1D", "P7D", "P7D")},
        {
            1: ("PT10M", "PT1H", "P1D"),
            2: ("PT1H", "P1D", "P7D"),
            3: ("PT1H", "content_action", "P7D"),
        },
    ],
    ids=[
        "milder at a higher severity",
        "milder with more prior violations",
        "ban then a timeout at a higher severity",
        "ban then a timeout at a higher band",
        "content action below a timeout at a higher severity",
    ],
)
def test_a_ladder_that_breaks_monotonicity_is_rejected(
    timeouts: dict[int, tuple[str, ...]],
) -> None:
    with pytest.raises(ValidationError, match="monoton"):
        SanctionLadderSpec.model_validate(standard_fields() | {"timeouts": timeouts})


def test_a_ladder_compares_durations_not_the_text_they_are_written_in() -> None:
    fields = standard_fields() | {
        "timeouts": {
            1: ("PT90M", "PT1H30M", "P1D"),
            2: ("PT90M", "PT1H30M", "P1D"),
            3: ("P1D",) * 3,
        }
    }
    assert SanctionLadderSpec.model_validate(fields).timeouts[1][0] == timeout("PT1H30M")


def test_a_ladder_that_is_milder_in_hours_than_in_days_is_rejected() -> None:
    fields = standard_fields() | {
        "timeouts": {1: ("PT10M", "P1D", "PT36H"), 2: ("PT10M", "P1D", "PT36H"), 3: ("P2D",) * 3}
    }
    SanctionLadderSpec.model_validate(fields)
    fields["timeouts"][1] = ("PT10M", "P2D", "PT36H")
    with pytest.raises(ValidationError, match="monoton"):
        SanctionLadderSpec.model_validate(fields)


@given(minutes=st.integers(min_value=1, max_value=9999))
def test_a_duration_written_in_minutes_reads_back_as_that_many_minutes(minutes: int) -> None:
    assert timeout(f"PT{minutes}M").duration == timedelta(minutes=minutes)


def test_the_longest_timeout_is_28_days_the_longest_a_chat_platform_allows() -> None:
    assert timedelta(days=28) == MAX_TIMEOUT
    assert timeout("P28D").duration == MAX_TIMEOUT
    assert timeout("PT672H").duration == MAX_TIMEOUT


@pytest.mark.parametrize("text", ["P29D", "P28DT1S", "PT673H", "PT40321M", "P9999D", "PT9999H"])
def test_a_timeout_over_28_days_must_be_written_as_a_ban(text: str) -> None:
    with pytest.raises(ValidationError, match="ban"):
        Sanction.model_validate(text)


@pytest.mark.parametrize(
    "duration",
    [
        *["P1Y", "P1W", "P1M", 3600, 3600.5, True, "10 minutes", "PT0S", "-PT5M", "P29D"],
        *[timedelta(days=29), timedelta(0), timedelta(seconds=-1), None, ["PT5M"]],
    ],
)
def test_the_dict_form_goes_through_the_same_duration_rules(duration: object) -> None:
    with pytest.raises(ValidationError):
        Sanction.model_validate({"kind": "timeout", "duration": duration})


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        ("PT10M", timedelta(minutes=10)),
        ("P3D", timedelta(days=3)),
        (timedelta(days=28), MAX_TIMEOUT),
    ],
)
def test_the_dict_form_accepts_an_iso_string_or_a_timedelta_in_range(
    duration: object, expected: timedelta
) -> None:
    assert Sanction.model_validate({"kind": "timeout", "duration": duration}).duration == expected


def test_a_ladder_cell_in_dict_form_over_the_cap_is_rejected_with_the_ladder() -> None:
    fields = standard_fields()
    fields["timeouts"][3] = ("P1D", {"kind": "timeout", "duration": "P1Y"}, "P7D")
    with pytest.raises(ValidationError, match="duration"):
        SanctionLadderSpec.model_validate(fields)


def messages_of(error: ValidationError) -> str:
    return " ".join(failure["msg"] for failure in error.errors(include_input=False))


@pytest.mark.parametrize("value", ["x" * 100_000, ["boom"] * 100_000, {"boom": "x" * 100_000}])
def test_an_unreadable_cell_is_never_echoed_beyond_the_limit(value: object) -> None:
    with pytest.raises(ValidationError) as caught:
        Sanction.model_validate(value)
    message = messages_of(caught.value)
    assert len(message) < 300
    assert "x" * (CLIP_LIMIT + 1) not in message
    assert "boom" not in message


def test_a_huge_first_floor_is_not_echoed() -> None:
    fields = standard_fields() | {"prior_band_floors": (10**3000, 10**3001, 10**3002)}
    with pytest.raises(ValidationError) as caught:
        SanctionLadderSpec.model_validate(fields)
    assert len(messages_of(caught.value)) < 200


def test_a_ladder_has_at_most_ten_bands() -> None:
    assert MAX_PRIOR_BANDS == 10

    def with_bands(count: int) -> dict[str, Any]:
        return {
            "prior_band_floors": tuple(range(count)),
            "timeouts": dict.fromkeys((1, 2, 3), ("PT1H",) * count),
        }

    assert len(SanctionLadderSpec.model_validate(with_bands(10)).prior_band_floors) == 10
    with pytest.raises(ValidationError):
        SanctionLadderSpec.model_validate(with_bands(11))
