from banhammer.models.wall_clock import WallClock
from models_guard import guard_settings


class Ticker:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_training_stops_before_the_run_does() -> None:
    ticker = Ticker()
    clock = WallClock(max_seconds=10, training_seconds=6, clock=ticker)
    assert not clock.training_expired
    ticker.now += 6
    assert clock.training_expired
    assert not clock.expired
    ticker.now += 4
    assert clock.expired
    assert clock.elapsed_seconds == 10


def test_the_limits_come_from_the_hours_of_the_settings() -> None:
    ticker = Ticker()
    clock = WallClock.from_settings(
        guard_settings(max_hours=2.0, scoring_reserve_hours=0.5), ticker
    )
    ticker.now += 1.49 * 3600
    assert not clock.training_expired
    ticker.now += 0.02 * 3600
    assert clock.training_expired
    assert not clock.expired
