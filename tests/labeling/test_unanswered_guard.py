import pytest

from banhammer.labeling import InvalidShareError, InvalidStreakError, UnansweredGuard


def guard(total: int = 10, streak: int = 3, share: float = 0.5) -> UnansweredGuard:
    return UnansweredGuard(total, streak, share, subject="pairs", remedy="the judge is wrong")


def test_answers_never_stop_the_run() -> None:
    limits = guard()
    for _ in range(100):
        limits.record(unanswered=False)


def test_a_streak_of_unanswered_stops_the_run_and_an_answer_breaks_it() -> None:
    limits = guard(total=100, streak=3, share=1.0)
    for unanswered in (True, True, False, True, True):
        limits.record(unanswered=unanswered)
    with pytest.raises(InvalidStreakError, match=r"3 pairs in a row.*the judge is wrong"):
        limits.record(unanswered=True)


def test_the_share_of_all_pairs_stops_the_run_as_soon_as_it_cannot_fall_back() -> None:
    limits = guard(total=10, streak=100, share=0.2)
    limits.record(unanswered=True)
    limits.record(unanswered=True)
    with pytest.raises(InvalidShareError, match=r"3 of 10 pairs.*max_invalid_share 0.2"):
        limits.record(unanswered=True)


def test_a_share_of_zero_stops_on_the_first_unanswered() -> None:
    with pytest.raises(InvalidShareError, match="1 of 10 pairs"):
        guard(share=0.0).record(unanswered=True)
