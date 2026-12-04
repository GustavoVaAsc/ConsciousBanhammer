import os
import signal
from collections.abc import Iterator, Mapping
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from banhammer.messages import (
    LanguageFilter,
    LanguageSettings,
    LexiconSignal,
    MessageMiner,
    MinorContentError,
    MinorSexualGuard,
    PatternSignal,
    ScamSignal,
    ScreeningError,
    ScreeningSettings,
    Signal,
    TextBatch,
    TextScreen,
    TierRule,
    TierSettings,
    ToxicitySignal,
)
from banhammer.messages.constants import SCREEN_BATCH_TEXTS
from banhammer.messages.errors import MiningError
from guard_cases import parametrized_texts
from messages_params import repository_document
from screen_doubles import QUOTED_TEXT, FailingSignal, PidSignal

CASES_SOURCE = Path(__file__).parent / "test_mining_signals.py"
WORKERS = 2
CORPUS_SIZE = 3_000
FILLER = [
    "hola a todos, que tal el dia",
    "the match was great, see you tomorrow",
    "eres un idiota",
    "te voy a matar",
    "I will kill you",
    "mi correo es alguien@example.com",
    "llamame al +52 55 1234 5678",
    "claim at https://free-gift.example/now",
    "get nitro at https://discord-nitro-gift.com",
    "see https://sub.maybe.example/x",
    "join https://discord.com/invite/abc",
    "",
    "   ",
    "ñandú, canción, ÁÉÍÓÚ ｆｕｌｌｗｉｄｔｈ",
    "x" * 4000,
]
TIERS = TierSettings(
    toxicity_strong=0.9,
    toxicity_weak=0.6,
    neighbour_min_cosine=0.8,
    critical_quota=10,
    strong_quota=10,
    weak_quota=10,
)
LANGUAGE = LanguageSettings(
    detector_languages=("en", "es"), min_length=1, confidence=0.5, mixed_confidence=0.9
)


def pattern_signals() -> list:
    return [
        LexiconSignal({"idiota", "estupido"}),
        PatternSignal.threats(),
        PatternSignal.personal_data(),
        ScamSignal({"free-gift.example"}, {"maybe.example"}),
    ]


def corpus() -> list[str]:
    """The cases of the guard tests, then random runs of them and of the filler texts."""
    pieces = [*parametrized_texts(CASES_SOURCE), *FILLER]
    drawn = np.random.default_rng(20261204)
    mixed = [
        " ".join(pieces[index] for index in drawn.integers(len(pieces), size=drawn.integers(1, 4)))
        for _ in range(CORPUS_SIZE)
    ]
    return [*pieces, *mixed]


def reference_screen(texts: list[str]) -> tuple[np.ndarray, dict[Signal, np.ndarray]]:
    """What one process gives with the classes alone, with no `TextScreen` in between."""
    flagged = MinorSexualGuard().flags(texts)
    batch = TextBatch.of(text for text, drop in zip(texts, flagged, strict=True) if not drop)
    return flagged, {signal.name: signal.score(batch) for signal in pattern_signals()}


@pytest.fixture(scope="module")
def texts() -> list[str]:
    return corpus()


@pytest.fixture(scope="module")
def parallel() -> Iterator[TextScreen]:
    with closing(TextScreen(WORKERS, pattern_signals())) as screen:
        yield screen


@pytest.fixture(scope="module")
def doubles() -> Iterator[TextScreen]:
    with closing(TextScreen(WORKERS, [PidSignal(), FailingSignal()])) as screen:
        yield screen


def test_the_corpus_is_large_enough_to_need_the_pool_and_has_both_kinds_of_message(
    texts: list[str],
) -> None:
    flagged = MinorSexualGuard().flags(texts)
    assert len(texts) > 4 * SCREEN_BATCH_TEXTS
    assert 0.1 < flagged.mean() < 0.9


def test_the_flags_of_the_pool_are_those_of_one_process_in_the_same_order(
    parallel: TextScreen, texts: list[str]
) -> None:
    serial = MinorSexualGuard().flags(texts)
    flags = parallel.flags(texts)
    assert flags.dtype == serial.dtype
    assert flags.tobytes() == serial.tobytes()


def test_the_flags_and_scores_of_the_pool_are_those_of_one_process_byte_for_byte(
    parallel: TextScreen, texts: list[str]
) -> None:
    flagged, scores = reference_screen(texts)
    screened = parallel.screen(texts)
    assert screened.flagged.tobytes() == flagged.tobytes()
    assert list(screened.scores) == list(scores)
    for name, expected in scores.items():
        assert screened.scores[name].dtype == expected.dtype
        assert screened.scores[name].tobytes() == expected.tobytes()
    assert any(score.any() for score in scores.values())


def test_a_screen_with_no_workers_gives_the_same_as_the_pool(
    parallel: TextScreen, texts: list[str]
) -> None:
    serial = TextScreen(0, pattern_signals()).screen(texts)
    pooled = parallel.screen(texts)
    assert serial.flagged.tobytes() == pooled.flagged.tobytes()
    assert {name: score.tobytes() for name, score in serial.scores.items()} == {
        name: score.tobytes() for name, score in pooled.scores.items()
    }


def test_the_batches_run_in_worker_processes_when_there_are_enough_of_them(
    doubles: TextScreen,
) -> None:
    screened = doubles.screen(["hola"] * (3 * SCREEN_BATCH_TEXTS))
    pids = {int(pid) for pid in screened.scores[Signal.SCAM]}
    assert pids
    assert os.getpid() not in pids


@pytest.mark.parametrize("workers", [0, 1])
def test_zero_or_one_worker_screens_in_the_calling_process(workers: int) -> None:
    screen = TextScreen(workers, [PidSignal()])
    screened = screen.screen(["hola"] * (3 * SCREEN_BATCH_TEXTS))
    assert {int(pid) for pid in screened.scores[Signal.SCAM]} == {os.getpid()}


def test_a_list_of_one_batch_screens_in_the_calling_process_without_starting_the_pool() -> None:
    screen = TextScreen(WORKERS, [PidSignal()])
    screened = screen.screen(["hola"] * SCREEN_BATCH_TEXTS)
    assert {int(pid) for pid in screened.scores[Signal.SCAM]} == {os.getpid()}
    screen.close()


def test_no_text_gives_empty_results_in_the_shape_of_a_full_one(parallel: TextScreen) -> None:
    screened = parallel.screen([])
    assert screened.flagged.dtype == np.bool_
    assert screened.flagged.shape == (0,)
    assert [score.shape for score in screened.scores.values()] == [(0,)] * 4
    assert parallel.flags([]).shape == (0,)


def test_the_scores_cover_the_unflagged_texts_only(parallel: TextScreen) -> None:
    texts = ["contenido sexual con una menor de edad", "te voy a matar", "hola"] * 400
    screened = parallel.screen(texts)
    assert int(screened.flagged.sum()) == 400
    assert {len(score) for score in screened.scores.values()} == {800}


def test_a_worker_error_crosses_the_process_boundary_without_the_text_it_failed_on(
    doubles: TextScreen,
) -> None:
    texts = ["hola"] * (2 * SCREEN_BATCH_TEXTS) + [QUOTED_TEXT] + ["hola"] * SCREEN_BATCH_TEXTS
    with pytest.raises(ScreeningError, match=r"ValueError on \d+ texts") as error:
        doubles.screen(texts)
    shown = "".join([str(error.value), repr(error.value), repr(error.value.__cause__)])
    assert QUOTED_TEXT not in shown
    assert "secret" not in shown


def test_the_pool_works_again_after_a_worker_error(doubles: TextScreen) -> None:
    assert doubles.flags(["hola"] * (2 * SCREEN_BATCH_TEXTS)).shape == (2 * SCREEN_BATCH_TEXTS,)


def test_a_closed_screen_starts_a_new_pool_when_it_is_used_again() -> None:
    screen = TextScreen(WORKERS, [PidSignal()])
    texts = ["hola"] * (2 * SCREEN_BATCH_TEXTS)
    screen.screen(texts)
    screen.close()
    screen.close()
    assert screen.screen(texts).flagged.shape == (len(texts),)
    screen.close()


def test_a_pool_has_no_more_workers_than_the_list_has_batches() -> None:
    screen = TextScreen(8, [PidSignal()])
    with closing(screen):
        screened = screen.screen(["hola"] * (3 * SCREEN_BATCH_TEXTS))
        assert len({int(pid) for pid in screened.scores[Signal.SCAM]}) <= 3
        longer = screen.screen(["hola"] * (6 * SCREEN_BATCH_TEXTS))
        assert longer.flagged.shape == (6 * SCREEN_BATCH_TEXTS,)


def test_a_worker_that_dies_gives_a_count_only_error_and_the_next_call_starts_a_new_pool() -> None:
    screen = TextScreen(WORKERS, [PidSignal()])
    texts = ["hola"] * (4 * SCREEN_BATCH_TEXTS)
    with closing(screen):
        pids = {int(pid) for pid in screen.screen(texts).scores[Signal.SCAM]}
        os.kill(pids.pop(), signal.SIGKILL)
        with pytest.raises(ScreeningError) as error:
            screen.screen(texts)
        assert str(error.value) == f"a screening worker died on a list of {len(texts)} texts"
        assert "hola" not in str(error.value)
        assert screen.screen(texts).flagged.shape == (len(texts),)


class FixedScorer:
    def score(self, texts: list[str]) -> np.ndarray:
        return np.full(len(texts), 0.7, dtype=np.float32)


class NoNeighbours:
    name = Signal.NEIGHBOUR

    def score(self, batch: TextBatch) -> np.ndarray:
        return np.zeros(len(batch.raw), dtype=np.float32)


class SpanishOrEnglish:
    def confidences(self, text: str) -> Mapping[str, float]:
        return {"en": 0.9, "es": 0.1} if text.startswith("the ") else {"en": 0.1, "es": 0.9}


def miner(screen: TextScreen) -> MessageMiner:
    return MessageMiner(
        [ToxicitySignal(FixedScorer()), NoNeighbours()],
        screen,
        TierRule(TIERS),
        LanguageFilter(SpanishOrEnglish(), LANGUAGE),
    )


def chunk(texts: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": [f"m{index}" for index in range(len(texts))],
            "channel_id": [f"c{index % 3}" for index in range(len(texts))],
            "text": texts,
            "stratum": [index % 2 for index in range(len(texts))],
        }
    )


def test_a_chunk_is_mined_to_the_same_candidates_and_counts_with_the_pool_as_without(
    parallel: TextScreen, texts: list[str]
) -> None:
    messages = chunk(texts)
    mined = miner(parallel).mine(3, messages)
    reference = miner(TextScreen(0, pattern_signals())).mine(3, messages)
    assert mined.candidates.columns == reference.candidates.columns
    assert mined.candidates.equals(reference.candidates)
    assert mined.stats == reference.stats
    assert mined.stats.minor_excluded > 0
    assert mined.candidates.height > 0


def test_the_miner_refuses_flagged_texts_with_a_count_only_error_through_the_pool(
    parallel: TextScreen,
) -> None:
    flagged = ["contenido sexual con una menor de edad"] * (2 * SCREEN_BATCH_TEXTS)
    with pytest.raises(MinorContentError, match=r"1000 of the 1001 selected") as error:
        miner(parallel).refuse_flagged(pl.Series(["hola", *flagged]))
    assert "menor" not in str(error.value)


def test_the_miner_needs_the_signals_of_the_screen_and_its_own_to_be_one_of_each_kind() -> None:
    with pytest.raises(MiningError, match="one of each signal"):
        MessageMiner(
            [ToxicitySignal(FixedScorer()), NoNeighbours()],
            TextScreen(0, pattern_signals()[:3]),
            TierRule(TIERS),
            LanguageFilter(SpanishOrEnglish(), LANGUAGE),
        )


def test_the_screening_settings_take_a_count_of_zero_or_more() -> None:
    assert ScreeningSettings(workers=0).workers == 0
    with pytest.raises(ValueError, match="workers"):
        ScreeningSettings(workers=-1)


def test_the_repository_params_give_a_worker_count() -> None:
    settings = ScreeningSettings.model_validate(repository_document()["screening"])
    assert settings.workers >= 0
