from pathlib import Path

import numpy as np
import polars as pl
import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import PilotSampler, PilotSettings


def settings(size: int = 200, dev_size: int = 400, min_per_class: int = 30) -> PilotSettings:
    return PilotSettings(
        review_dir=Path("review/messages/pilot"),
        size=size,
        dev_size=dev_size,
        min_per_class=min_per_class,
        require_dev_draw=False,
    )


def strata(**counts: int) -> pl.DataFrame:
    rows = [
        (f"{verdict}|{n:05d}", verdict.upper())
        for verdict, count in counts.items()
        for n in range(count)
    ]
    return pl.DataFrame(rows, schema=["pair_id", "verdict"], orient="row")


def sampler(seed: int = 1, **overrides: int) -> PilotSampler:
    return PilotSampler(settings(**overrides), np.random.default_rng(seed))


def counts(frame: pl.DataFrame) -> dict[str, int]:
    return {verdict.value: int((frame["verdict"] == verdict.value).sum()) for verdict in Verdict}


POOL = strata(v0=5000, v1=800, v2=300, v3=60)


def test_the_pilot_has_its_size_and_at_least_the_minimum_of_every_class() -> None:
    draw = sampler().draw(POOL)
    assert draw.pilot.height == 200
    assert all(count >= 30 for count in counts(draw.pilot).values())
    assert counts(draw.pilot)["V0"] > counts(draw.pilot)["V1"] >= counts(draw.pilot)["V2"]


def test_the_rest_beyond_the_minimum_is_shared_by_what_is_left_of_each_class() -> None:
    draw = sampler(size=240, dev_size=0, min_per_class=30).draw(POOL)
    assert counts(draw.pilot) == {"V0": 129, "V1": 45, "V2": 35, "V3": 31}
    assert draw.dev.height == 0
    assert not any(entry.dev for entry in draw.report)
    assert not any(entry.dev_short for entry in draw.report)


def test_the_dev_set_is_disjoint_from_the_pilot_and_has_its_own_size_and_minimums() -> None:
    draw = sampler().draw(POOL)
    assert draw.dev.height == 400
    assert set(draw.pilot["pair_id"]).isdisjoint(draw.dev["pair_id"])
    assert counts(draw.dev)["V3"] == 30
    assert all(count >= 30 for count in counts(draw.dev).values())


def test_a_class_with_fewer_than_the_minimum_gives_all_it_has_and_is_reported() -> None:
    draw = sampler().draw(strata(v0=5000, v1=800, v2=300, v3=12))
    assert counts(draw.pilot)["V3"] == 12
    assert counts(draw.dev)["V3"] == 0
    assert draw.pilot.height == 200
    report = {entry.verdict: entry for entry in draw.report}
    assert report[Verdict.V3].available == 12
    assert (report[Verdict.V3].pilot_short, report[Verdict.V3].dev_short) == (True, True)
    assert not report[Verdict.V0].pilot_short
    assert not report[Verdict.V0].dev_short


def test_a_pool_smaller_than_the_request_gives_everything_it_has() -> None:
    draw = sampler(size=200, dev_size=400).draw(strata(v0=50, v1=40, v2=35, v3=31))
    assert draw.pilot.height == 156
    assert draw.dev.height == 0


def test_a_missing_class_is_reported_with_none_available() -> None:
    draw = sampler().draw(strata(v0=500, v1=300, v2=100))
    report = {entry.verdict: entry for entry in draw.report}
    assert report[Verdict.V3].available == 0
    assert report[Verdict.V3].pilot_short
    assert draw.pilot.height == 200


def test_the_draw_follows_the_seed_and_not_the_order_of_the_rows() -> None:
    first = sampler(seed=3).draw(POOL)
    assert first.pilot.equals(sampler(seed=3).draw(POOL).pilot)
    assert first.pilot.equals(
        sampler(seed=3).draw(POOL.sample(fraction=1.0, shuffle=True, seed=9)).pilot
    )
    assert not first.pilot.equals(sampler(seed=4).draw(POOL).pilot)


def test_the_pilot_is_not_ordered_by_class() -> None:
    verdicts = sampler().draw(POOL).pilot["verdict"].to_list()
    assert verdicts != sorted(verdicts)
    assert len(set(verdicts[:20])) > 1


def test_a_pair_is_never_in_the_pilot_twice() -> None:
    draw = sampler().draw(POOL)
    assert draw.pilot["pair_id"].n_unique() == draw.pilot.height
    assert draw.dev["pair_id"].n_unique() == draw.dev.height


def test_pairs_without_a_verdict_are_never_drawn() -> None:
    pool = pl.concat(
        [
            POOL,
            pl.DataFrame({"pair_id": ["x|1", "x|2"], "verdict": [None, None]}, schema=POOL.schema),
        ]
    )
    draw = sampler().draw(pool)
    assert not {"x|1", "x|2"} & (set(draw.pilot["pair_id"]) | set(draw.dev["pair_id"]))


@pytest.mark.parametrize(("size", "minimum"), [(100, 30), (119, 30)])
def test_minimums_that_do_not_fit_in_the_pilot_are_refused(size: int, minimum: int) -> None:
    with pytest.raises(ValueError, match="min_per_class"):
        settings(size=size, min_per_class=minimum)
