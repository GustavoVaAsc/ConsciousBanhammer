import logging
from collections.abc import Callable, Mapping

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.core.seeding import Seeder
from banhammer.messages import (
    ChannelSampler,
    DropReason,
    LanguageFilter,
    LanguageSettings,
    SamplingError,
    SamplingSettings,
)
from banhammer.messages.constants import SAMPLING_STREAM
from message_frames import EPOCH, raw_frame

ENGLISH = "hello there everyone"
SPANISH = "hola a todos los presentes"
MIXED = "hello there todos los presentes"
FRENCH = "bonjour tout le monde ici"
LANGUAGE = LanguageSettings(
    detector_languages=("en", "es"), min_length=10, confidence=0.6, mixed_confidence=0.2
)


class SpyDetector:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def confidences(self, text: str) -> Mapping[str, float]:
        self.seen.append(text)
        if text == FRENCH:
            return {"en": 0.05, "es": 0.05, "fr": 0.9}
        if text == SPANISH:
            return {"en": 0.05, "es": 0.9, "fr": 0.05}
        if text == MIXED:
            return {"en": 0.7, "es": 0.25, "fr": 0.05}
        return {"en": 0.9, "es": 0.05, "fr": 0.05}


def plan(
    max_messages: int, window_size: int, strata: int, english_share: float = 1.0, **limits: float
) -> SamplingSettings:
    return SamplingSettings.model_validate(
        {
            "max_messages": max_messages,
            "window_size": window_size,
            "strata": strata,
            "language_share": {"en": english_share, "es": 1 - english_share},
            "quota_tolerance": 0.0,
            "max_examined_factor": 1000,
        }
        | limits
    )


def sampler_for(config: SamplingSettings, seed: int, detector: SpyDetector) -> ChannelSampler:
    language = LanguageFilter(detector, LANGUAGE)
    return ChannelSampler(config, Seeder(seed).numpy_generator(SAMPLING_STREAM), language)


def sampler(
    max_messages: int = 1000,
    window_size: int = 5,
    strata: int = 3,
    seed: int = 0,
    english_share: float = 1.0,
    **limits: float,
) -> ChannelSampler:
    config = plan(max_messages, window_size, strata, english_share, **limits)
    return sampler_for(config, seed, SpyDetector())


def pool(
    channel_sizes: dict[str, int],
    french: Callable[[str, int], bool] = lambda *_: False,
    spanish: Callable[[str, int], bool] = lambda *_: False,
) -> pl.LazyFrame:
    rows = [
        {
            "message_id": f"{channel}-{index:04d}",
            "channel_id": channel,
            "text": _text(channel, index, french, spanish),
        }
        for channel, size in channel_sizes.items()
        for index in range(size)
    ]
    frame = raw_frame(rows).drop("is_bot")
    offsets = pl.int_range(pl.len()).over("channel_id")
    return frame.with_columns(
        (pl.lit(EPOCH) + pl.duration(seconds=offsets)).dt.cast_time_unit("us").alias("timestamp")
    ).lazy()


def _text(
    channel: str,
    index: int,
    french: Callable[[str, int], bool],
    spanish: Callable[[str, int], bool],
) -> str:
    if french(channel, index):
        return FRENCH
    return SPANISH if spanish(channel, index) else ENGLISH


CHANNELS = {f"c{k:02d}": size for k, size in enumerate([3, 8, 8, 12, 20, 33, 47, 50, 90, 120])}


def ids(result_frame: pl.DataFrame) -> list[str]:
    return result_frame["message_id"].to_list()


def test_the_sample_never_exceeds_the_cap_and_is_a_subset_of_the_pool() -> None:
    frame = pool(CHANNELS)
    result = sampler(max_messages=100, window_size=5, strata=5).sample(frame)
    assert result.sampled.height <= 100
    assert set(ids(result.sampled)) <= set(ids(frame.collect()))
    assert result.sampled["message_id"].is_unique().all()


def test_a_cap_above_the_pool_keeps_every_message_with_language_columns() -> None:
    frame = pool(CHANNELS).collect()
    result = sampler(max_messages=10_000).sample(frame.lazy())
    assert sorted(ids(result.sampled)) == sorted(ids(frame))
    assert {"language", "language_confidence", "is_mixed", "stratum"} <= set(result.sampled.columns)


def test_strata_are_deciles_of_channel_size_with_equal_channel_counts() -> None:
    result = sampler(max_messages=10_000, strata=5).sample(pool(CHANNELS))
    stratum_of = dict(
        result.sampled.group_by("channel_id").agg(pl.col("stratum").first()).iter_rows()
    )
    by_size = sorted(CHANNELS, key=lambda channel: (CHANNELS[channel], channel))
    assert [stratum_of[channel] for channel in by_size] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert result.eligible_per_stratum == {0: 11, 1: 20, 2: 53, 3: 97, 4: 210}


def test_strata_share_the_budget_equally_instead_of_following_pool_size() -> None:
    result = sampler(max_messages=100, window_size=1, strata=5).sample(pool(CHANNELS))
    assert result.sampled_per_stratum == {0: 11, 1: 20, 2: 23, 3: 23, 4: 23}
    assert sum(result.sampled_per_stratum.values()) == 100


def test_messages_are_taken_in_whole_contiguous_windows_of_a_channel() -> None:
    result = sampler(max_messages=40, window_size=5, strata=1).sample(
        pool({"big": 60, "other": 60})
    )
    for _, group in result.sampled.group_by("channel_id"):
        positions = sorted(int(identifier.split("-")[1]) for identifier in group["message_id"])
        windows = [positions[i : i + 5] for i in range(0, len(positions), 5)]
        assert all(window == list(range(window[0], window[0] + 5)) for window in windows)
        assert all(window[0] % 5 == 0 for window in windows)


def test_windows_follow_the_candidate_order_not_the_raw_order() -> None:
    frame = pool({"c": 10}).filter(pl.col("message_id") != "c-0002")
    result = sampler(max_messages=100, window_size=3, strata=1).sample(frame)
    assert result.sampled.height == 9


def test_windows_are_cut_before_the_language_filter_so_it_never_shifts_a_boundary() -> None:
    frame = pool({"c": 10}, french=lambda _, index: index in {2, 3})
    first_window = {"c-0000", "c-0001", "c-0004"}
    second_window = {f"c-{index:04d}" for index in range(5, 10)}
    outcomes = {
        frozenset(
            ids(sampler(max_messages=5, window_size=5, strata=1, seed=seed).sample(frame).sampled)
        )
        for seed in range(20)
    }
    assert outcomes == {frozenset(first_window), frozenset(second_window)}


def test_the_cap_counts_kept_messages_and_only_kept_messages_are_sampled() -> None:
    frame = pool({"a": 100, "b": 100}, french=lambda _, index: index % 2 == 0)
    result = sampler(max_messages=20, window_size=5, strata=1).sample(frame)
    assert 16 <= result.sampled.height <= 20
    assert set(result.sampled["language"]) == {"en"}
    assert result.dropped_in_drawn_windows[DropReason.OTHER_LANGUAGE] > 0


def test_language_identification_only_sees_messages_of_the_drawn_windows() -> None:
    detector = SpyDetector()
    frame = pool({f"c{k}": 100 for k in range(10)})
    result = sampler_for(plan(20, 5, 1), 0, detector).sample(frame)
    assert result.sampled.height == 20
    assert result.examined_in_drawn_windows == len(detector.seen)
    assert result.examined_in_drawn_windows <= 40
    assert sum(result.dropped_in_drawn_windows.values()) == 0


def test_the_output_is_ordered_by_channel_then_time() -> None:
    shuffled = pool(CHANNELS).collect().sample(fraction=1.0, shuffle=True, seed=3)
    result = sampler(max_messages=60, window_size=4).sample(shuffled.lazy())
    ordered = result.sampled.sort("channel_id", "timestamp", "message_id")
    assert ids(result.sampled) == ids(ordered)


def test_the_same_seed_gives_the_same_sample_and_another_seed_a_different_one() -> None:
    frame = pool(CHANNELS)
    first = ids(sampler(max_messages=80, seed=1).sample(frame).sampled)
    again = ids(sampler(max_messages=80, seed=1).sample(frame).sampled)
    other = ids(sampler(max_messages=80, seed=2).sample(frame).sampled)
    assert first == again
    assert first != other


def test_the_input_row_order_does_not_change_the_sample() -> None:
    frame = pool(CHANNELS)
    shuffled = frame.collect().sample(fraction=1.0, shuffle=True, seed=9).lazy()
    first = ids(sampler(max_messages=80).sample(frame).sampled)
    second = ids(sampler(max_messages=80).sample(shuffled).sampled)
    assert first == second


def test_an_empty_pool_gives_an_empty_sample() -> None:
    result = sampler().sample(pool({}))
    assert result.sampled.height == 0
    assert "stratum" in result.sampled.columns
    assert result.eligible_per_stratum == {}
    assert result.examined_in_drawn_windows == 0


def test_more_strata_than_channels_leaves_strata_empty() -> None:
    result = sampler(max_messages=100, strata=10).sample(pool({"a": 10, "b": 20}))
    assert set(result.sampled["stratum"]) == {0, 5}
    assert result.sampled.height == 30


def test_a_frame_without_the_needed_columns_is_rejected() -> None:
    with pytest.raises(SamplingError, match="channel_id"):
        sampler().sample(pool(CHANNELS).drop("channel_id"))


@given(
    sizes=st.lists(st.integers(1, 40), min_size=1, max_size=12),
    cap=st.integers(1, 300),
    window=st.integers(1, 8),
    strata=st.integers(1, 6),
    seed=st.integers(0, 50),
)
@settings(deadline=None, max_examples=60)
def test_any_pool_gives_a_capped_whole_window_sample(
    sizes: list[int], cap: int, window: int, strata: int, seed: int
) -> None:
    channels = {f"c{k:02d}": size for k, size in enumerate(sizes)}
    cap = max(cap, window * strata)
    result = sampler(max_messages=cap, window_size=window, strata=strata, seed=seed).sample(
        pool(channels)
    )
    assert result.sampled.height <= cap
    per_stratum = dict(result.sampled.group_by("stratum").len().iter_rows())
    assert per_stratum == {s: n for s, n in result.sampled_per_stratum.items() if n}
    for channel, group in result.sampled.group_by("channel_id"):
        size = channels[channel[0]]
        positions = sorted(int(i.split("-")[1]) for i in group["message_id"])
        for window_index in {p // window for p in positions}:
            expected = min(window, size - window_index * window)
            assert sum(p // window == window_index for p in positions) == expected


@given(
    sizes=st.lists(st.integers(5, 40), min_size=1, max_size=6),
    cap=st.integers(1, 120),
    seed=st.integers(0, 20),
)
@settings(deadline=None, max_examples=40)
def test_with_language_drops_the_sample_is_capped_english_and_within_candidates(
    sizes: list[int], cap: int, seed: int
) -> None:
    channels = {f"c{k:02d}": size for k, size in enumerate(sizes)}
    frame = pool(channels, french=lambda _, index: index % 3 == 0)
    cap = max(cap, 8)
    result = sampler(max_messages=cap, window_size=4, strata=2, seed=seed).sample(frame)
    assert result.sampled.height <= cap
    assert set(result.sampled["language"]) <= {"en"}
    assert set(ids(result.sampled)) <= set(ids(frame.collect()))
    assert np.sum(list(result.eligible_per_stratum.values())) == sum(sizes)


def spanish_channels(*names: str) -> Callable[[str, int], bool]:
    return lambda channel, _: channel in names


def per_language(result_frame: pl.DataFrame) -> dict[str, int]:
    return dict(result_frame.group_by("language").len().iter_rows())


def test_each_language_gets_its_share_though_the_pool_is_mostly_english() -> None:
    channels = {f"e{k}": 100 for k in range(6)} | {f"s{k}": 100 for k in range(2)}
    frame = pool(channels, spanish=lambda channel, _: channel.startswith("s"))
    result = sampler(max_messages=100, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert per_language(result.sampled) == {"en": 50, "es": 50}
    assert result.quota_per_language == {"en": 50, "es": 50}


def test_unequal_shares_split_the_cap_in_that_proportion() -> None:
    channels = {f"e{k}": 100 for k in range(4)} | {f"s{k}": 100 for k in range(4)}
    frame = pool(channels, spanish=lambda channel, _: channel.startswith("s"))
    result = sampler(max_messages=100, window_size=5, strata=1, english_share=0.7).sample(frame)
    assert per_language(result.sampled) == {"en": 70, "es": 30}


def test_a_language_that_cannot_fill_its_quota_is_not_made_up_with_the_other_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    channels = {"e0": 100, "e1": 100, "s0": 20}
    frame = pool(channels, spanish=spanish_channels("s0"))
    with caplog.at_level(logging.WARNING):
        result = sampler(max_messages=100, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert per_language(result.sampled) == {"en": 50, "es": 20}
    assert result.quota_per_language == {"en": 50, "es": 50}
    assert [record.getMessage() for record in caplog.records] == [
        "language es sampled 20 of its quota of 50 messages"
    ]
    assert SPANISH not in caplog.text


def test_a_filled_quota_logs_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    frame = pool({"e": 100, "s": 100}, spanish=spanish_channels("s"))
    with caplog.at_level(logging.WARNING):
        sampler(max_messages=40, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert not caplog.records


def test_what_a_language_leaves_unfilled_in_a_small_stratum_passes_to_the_larger_ones() -> None:
    frame = pool(
        {"small": 10, "big-1": 400, "big-2": 400}, spanish=lambda _, index: index % 10 >= 5
    )
    result = sampler(max_messages=100, window_size=5, strata=3, english_share=0.5).sample(frame)
    assert per_language(result.sampled) == {"en": 50, "es": 50}
    assert result.sampled_per_stratum[0] == 10
    assert result.sampled_per_stratum[2] == 50


def test_a_window_that_would_overflow_a_language_is_left_out_not_cut() -> None:
    frame = pool({"s": 60}, spanish=spanish_channels("s"))
    result = sampler(max_messages=22, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert per_language(result.sampled) == {"es": 10}
    positions = sorted(int(identifier.split("-")[1]) for identifier in result.sampled["message_id"])
    assert all(positions[i : i + 5] == list(range(positions[i], positions[i] + 5)) for i in (0, 5))


def test_a_mixed_message_counts_for_the_language_it_was_identified_as() -> None:
    frame = pool({"c": 40}).with_columns(pl.lit(MIXED).alias("text"))
    result = sampler(max_messages=20, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert per_language(result.sampled) == {"en": 10}
    assert result.sampled["is_mixed"].all()


def test_the_same_seed_gives_the_same_bilingual_sample() -> None:
    channels = {f"e{k}": 60 for k in range(3)} | {f"s{k}": 60 for k in range(3)}
    frame = pool(channels, spanish=lambda channel, _: channel.startswith("s"))
    first = ids(sampler(max_messages=60, seed=4, english_share=0.5).sample(frame).sampled)
    again = ids(sampler(max_messages=60, seed=4, english_share=0.5).sample(frame).sampled)
    other = ids(sampler(max_messages=60, seed=5, english_share=0.5).sample(frame).sampled)
    assert first == again
    assert first != other


@given(
    english=st.lists(st.integers(1, 40), min_size=1, max_size=5),
    spanish=st.lists(st.integers(1, 40), min_size=1, max_size=5),
    cap=st.integers(1, 200),
    share=st.sampled_from([0.0, 0.25, 0.5, 0.8, 1.0]),
    seed=st.integers(0, 30),
)
@settings(deadline=None, max_examples=60)
def test_no_language_ever_exceeds_its_quota_and_a_language_without_quota_is_absent(
    english: list[int], spanish: list[int], cap: int, share: float, seed: int
) -> None:
    channels = {f"e{k}": n for k, n in enumerate(english)} | {
        f"s{k}": n for k, n in enumerate(spanish)
    }
    window = 4
    cap = max(cap, 8 * window * 2)
    frame = pool(channels, spanish=lambda channel, _: channel.startswith("s"))
    result = sampler(
        max_messages=cap, window_size=window, strata=2, seed=seed, english_share=share
    ).sample(frame)
    counts = per_language(result.sampled)
    for language, quota in result.quota_per_language.items():
        assert counts.get(language, 0) <= quota
        if quota == 0:
            assert language not in counts
    assert result.sampled.height <= cap


def stray_windows(channel: str, strays: int, size: int = 20) -> Callable[[str, int], bool]:
    return lambda name, index: name == channel and index % size >= strays


def test_windows_with_a_stray_of_a_full_language_are_not_starved_within_the_tolerance() -> None:
    channels = {"en": 400, "es": 400}
    spanish = stray_windows("es", strays=1)
    frame = pool(channels, spanish=spanish)
    result = sampler(
        max_messages=200, window_size=20, strata=1, english_share=0.5, quota_tolerance=0.3
    ).sample(frame)
    counts = per_language(result.sampled)
    assert counts["es"] >= 100
    assert 100 <= counts["en"] <= 130
    assert counts["es"] <= 130


def test_the_allowance_is_spent_one_message_at_a_time_and_then_windows_are_skipped() -> None:
    frame = pool({"es": 400}, spanish=stray_windows("es", strays=1, size=5))
    tight = sampler(
        max_messages=200, window_size=5, strata=1, english_share=0.1, quota_tolerance=0.0
    ).sample(frame)
    roomy = sampler(
        max_messages=200, window_size=5, strata=1, english_share=0.1, quota_tolerance=0.5
    ).sample(frame)
    assert per_language(tight.sampled) == {"en": 20, "es": 80}
    assert per_language(roomy.sampled) == {"en": 30, "es": 120}
    assert roomy.overshoot_per_language == {"en": 10, "es": 0}
    assert tight.overshoot_per_language == {"en": 0, "es": 0}


def test_a_window_of_only_a_full_language_is_never_admitted_into_the_allowance() -> None:
    frame = pool({"en": 400, "es": 400}, spanish=spanish_channels("es"))
    for seed in range(10):
        result = sampler(
            max_messages=40,
            window_size=5,
            strata=1,
            seed=seed,
            english_share=0.5,
            quota_tolerance=0.9,
        ).sample(frame)
        assert per_language(result.sampled) == {"en": 20, "es": 20}


def test_the_allowance_is_one_budget_for_the_whole_sample_not_one_per_stratum() -> None:
    frame = pool({"a": 200, "b": 400, "c": 800}, spanish=lambda _, index: index % 5 != 0)
    result = sampler(
        max_messages=200, window_size=5, strata=3, english_share=0.1, quota_tolerance=0.9
    ).sample(frame)
    allowance = 18
    assert per_language(result.sampled)["en"] == 38
    assert per_language(result.sampled)["en"] <= result.quota_per_language["en"] + allowance
    assert result.overshoot_per_language["en"] == 18


def test_allowance_is_charged_only_for_messages_beyond_the_whole_quota() -> None:
    frame = pool({"a": 600, "b": 1200}, spanish=lambda _, index: index % 10 < 7)
    result = sampler(
        max_messages=400, window_size=10, strata=2, english_share=0.1, quota_tolerance=0.9
    ).sample(frame)
    assert per_language(result.sampled)["en"] == 75
    assert result.overshoot_per_language["en"] == 35
    assert per_language(result.sampled)["en"] <= 40 + 36


def test_a_trimmed_batch_that_still_finishes_every_quota_is_not_a_cap_hit() -> None:
    frame = pool({"c": 2000}, french=lambda _, index: index % 5 >= 2)
    result = sampler(
        max_messages=24, window_size=5, strata=1, english_share=1.0, max_examined_factor=3
    ).sample(frame)
    assert per_language(result.sampled) == {"en": 24}
    assert result.examined_in_drawn_windows == 70
    assert not result.examined_cap_hit


@given(
    stride=st.integers(2, 7),
    cap=st.integers(40, 200),
    share=st.sampled_from([0.25, 0.5, 0.75]),
    tolerance=st.sampled_from([0.0, 0.05, 0.2, 0.5]),
    seed=st.integers(0, 30),
)
@settings(deadline=None, max_examples=60)
def test_no_language_exceeds_its_quota_by_more_than_its_allowance(
    stride: int, cap: int, share: float, tolerance: float, seed: int
) -> None:
    channels = {f"c{k}": 90 for k in range(6)}
    frame = pool(channels, spanish=lambda channel, index: (index + len(channel)) % stride == 0)
    config = plan(cap, 4, 2, share, quota_tolerance=tolerance)
    result = sampler_for(config, seed, SpyDetector()).sample(frame)
    counts = per_language(result.sampled)
    allowances = config.language_allowances()
    for language, quota in result.quota_per_language.items():
        assert counts.get(language, 0) <= quota + allowances[language]
        assert result.overshoot_per_language[language] == max(0, counts.get(language, 0) - quota)


def test_detection_stops_at_the_examination_cap_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = pool({"en": 2000})
    with caplog.at_level(logging.WARNING):
        result = sampler(
            max_messages=40, window_size=5, strata=1, english_share=0.5, max_examined_factor=3
        ).sample(frame)
    assert result.examined_in_drawn_windows == 120
    assert result.examined_cap_hit
    assert per_language(result.sampled) == {"en": 20}
    assert any("examination limit" in record.getMessage() for record in caplog.records)
    assert SPANISH not in caplog.text


def test_the_last_batch_is_cut_so_the_cap_is_never_overshot() -> None:
    frame = pool({"en": 2100})
    result = sampler(
        max_messages=40, window_size=7, strata=1, english_share=0.5, max_examined_factor=3
    ).sample(frame)
    assert result.examined_in_drawn_windows == 119
    assert result.examined_cap_hit


def test_a_stratum_that_examines_less_than_its_share_leaves_the_rest_to_the_larger_ones() -> None:
    frame = pool({"small": 10, "big": 2000})
    result = sampler(
        max_messages=40, window_size=5, strata=2, english_share=0.5, max_examined_factor=3
    ).sample(frame)
    assert result.examined_in_drawn_windows == 120


def test_a_pool_that_fills_both_quotas_within_the_cap_does_not_hit_it() -> None:
    frame = pool({"en": 400, "es": 400}, spanish=spanish_channels("es"))
    result = sampler(max_messages=40, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert not result.examined_cap_hit
    assert result.examined_in_drawn_windows < 800


def test_a_small_shortfall_is_only_informational_and_a_large_one_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    small = pool({"en": 100, "es": 47}, spanish=spanish_channels("es"))
    with caplog.at_level(logging.INFO, logger="banhammer.messages.sampling"):
        sampler(max_messages=100, window_size=5, strata=1, english_share=0.5).sample(small)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, "language es sampled 47 of its quota of 50 messages")
    ]
    caplog.clear()
    large = pool({"en": 100, "es": 20}, spanish=spanish_channels("es"))
    with caplog.at_level(logging.INFO, logger="banhammer.messages.sampling"):
        sampler(max_messages=100, window_size=5, strata=1, english_share=0.5).sample(large)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, "language es sampled 20 of its quota of 50 messages")
    ]


def test_a_bilingual_pool_is_examined_only_as_far_as_needed() -> None:
    frame = pool(
        {f"e{k}": 200 for k in range(5)} | {f"s{k}": 200 for k in range(5)},
        spanish=lambda channel, _: channel.startswith("s"),
    )
    result = sampler(max_messages=40, window_size=5, strata=1, english_share=0.5).sample(frame)
    assert per_language(result.sampled) == {"en": 20, "es": 20}
    assert result.examined_in_drawn_windows < 400
