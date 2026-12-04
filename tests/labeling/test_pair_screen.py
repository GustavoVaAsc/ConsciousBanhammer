import numpy as np
import polars as pl
from numpy.typing import NDArray

from banhammer.labeling.pair_screen import MinorPairScreen
from banhammer.messages import MinorSexualGuard


class RecordingGuard:
    def __init__(self, flagged: set[str]) -> None:
        self.flagged = flagged
        self.seen: list[list[str]] = []

    def flags(self, texts: list[str]) -> NDArray[np.bool_]:
        self.seen.append(list(texts))
        return np.asarray([text in self.flagged for text in texts], dtype=bool)


def items(**columns: list[str | None]) -> pl.DataFrame:
    return pl.DataFrame(columns)


def test_the_target_is_screened_as_shown_the_invocation_then_a_space_then_the_text() -> None:
    guard = RecordingGuard({"!nsfw loli"})
    frame = items(
        pair_id=["p1", "p2"],
        invocation=["!nsfw", None],
        text=["loli", "hola"],
        parent_text=["a", "b"],
    )
    assert MinorPairScreen(guard).flagged(frame) == ["p1"]
    assert guard.seen[0] == ["!nsfw loli", "hola"]


def test_the_parent_is_passed_to_the_guard_unchanged() -> None:
    guard = RecordingGuard({"loli parent"})
    frame = items(
        pair_id=["p1", "p2"],
        invocation=["!nsfw", "!x"],
        text=["hola", "hey"],
        parent_text=["loli parent", "Other   Parent"],
    )
    assert MinorPairScreen(guard).flagged(frame) == ["p1"]
    assert guard.seen[1] == ["loli parent", "Other   Parent"]


def test_a_null_invocation_and_a_null_parent_are_screened_without_error() -> None:
    guard = RecordingGuard(set())
    frame = items(pair_id=["p1"], invocation=[None], text=["hola"], parent_text=[None])
    assert MinorPairScreen(guard).flagged(frame) == []
    assert guard.seen == [["hola"], [""]]


def test_a_frame_without_an_invocation_column_screens_the_text_alone() -> None:
    guard = RecordingGuard({"loli"})
    frame = items(pair_id=["p1"], text=["loli"], parent_text=["ok"])
    assert MinorPairScreen(guard).flagged(frame) == ["p1"]
    assert guard.seen[0] == ["loli"]


def test_the_real_guard_flags_an_invocation_that_only_the_joined_text_completes() -> None:
    frame = items(
        pair_id=["p1"], invocation=["!kids"], text=["sexual content"], parent_text=["hola"]
    )
    assert MinorPairScreen(MinorSexualGuard()).flagged(frame) == ["p1"]
