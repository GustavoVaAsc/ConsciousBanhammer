import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from banhammer.messages import (
    DuplicateGrouper,
    LanguageFilter,
    LanguageSettings,
    LexiconSignal,
    MessageMiner,
    MiningDesign,
    MiningProvenance,
    MiningStage,
    MiningStore,
    MinorContentError,
    PatternSignal,
    ScamSignal,
    ScreenedTexts,
    Signal,
    TextBatch,
    TextScreen,
    TierRule,
    TierSettings,
    ToxicitySettings,
    ToxicitySignal,
    channel_strata,
    guard_version,
)
from banhammer.messages import mining_fingerprint as fingerprint_module
from banhammer.messages.channel_strata import CHANNEL_SIZE
from dedup_corpus import E1, E1_SHOUTED, E2, S1, S2, dedup_settings, embedder

TIERS = TierSettings(
    toxicity_strong=0.9,
    toxicity_weak=0.6,
    neighbour_min_cosine=0.8,
    critical_quota=2,
    strong_quota=2,
    weak_quota=2,
)
LANGUAGE = LanguageSettings(
    detector_languages=("en", "es"), min_length=1, confidence=0.5, mixed_confidence=0.9
)


def candidates(rows: list[tuple[str, str, bool]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": [row[0] for row in rows],
            "channel_id": ["c"] * len(rows),
            "language": ["es"] * len(rows),
            "stratum": [0] * len(rows),
            "toxicity": [0.0] * len(rows),
            "lexicon": [0.0] * len(rows),
            "threat": [0.0] * len(rows),
            "pii": [0.0] * len(rows),
            "scam": [0.0] * len(rows),
            "neighbour": [0.0] * len(rows),
            "tier": [row[1] for row in rows],
        }
    ).with_columns(pl.Series("in_pool_input", [row[2] for row in rows]))


def draw(rows: list[tuple[str, str, bool]], seed: int = 0) -> tuple[pl.DataFrame, dict, dict]:
    table = candidates(rows)
    pool = table.filter(pl.col("in_pool_input"))["message_id"]
    designed = MiningDesign(TIERS, np.random.default_rng(seed)).draw(
        table.drop("in_pool_input"), pool
    )
    return designed.candidates, designed.population, designed.drawn


def test_each_tier_is_a_simple_random_sample_outside_the_pool_with_its_probability() -> None:
    rows = [(f"s{index}", "strong", False) for index in range(8)]
    rows += [(f"w{index}", "weak", False) for index in range(3)]
    rows += [("p0", "strong", True), ("p1", "strong", True)]
    result, population, drawn = draw(rows)
    strong = result.filter(pl.col("tier") == "strong")
    assert (population["strong"], drawn["strong"]) == (8, 2)
    assert strong.filter(pl.col("selected")).height == 2
    assert not strong.filter(pl.col("in_pool") & pl.col("selected")).height
    assert strong["draw_probability"].to_list() == [pytest.approx(2 / 8)] * strong.height
    weak = result.filter(pl.col("tier") == "weak")
    assert (population["weak"], drawn["weak"]) == (3, 2)
    assert weak["draw_probability"].to_list() == [pytest.approx(2 / 3)] * 3


def test_a_tier_below_its_quota_is_taken_whole_with_probability_one() -> None:
    result, population, drawn = draw([("a", "critical", False)])
    assert (population["critical"], drawn["critical"]) == (1, 1)
    assert result["draw_probability"].to_list() == [1.0]
    assert result["selected"].to_list() == [True]


def test_the_draw_depends_on_the_seed_and_the_candidate_set_not_on_the_row_order() -> None:
    rows = [(f"s{index:02d}", "strong", False) for index in range(20)]
    forward, _, _ = draw(rows, seed=3)
    backward, _, _ = draw(list(reversed(rows)), seed=3)
    assert (
        forward.filter("selected")["message_id"].to_list()
        == backward.filter("selected")["message_id"].to_list()
    )


def test_the_draw_is_unbiased_in_expectation() -> None:
    rows = [(f"s{index:02d}", "strong", False) for index in range(10)]
    counts = np.zeros(10)
    for seed in range(400):
        result, _, _ = draw(rows, seed=seed)
        counts += result.sort("message_id")["selected"].to_numpy()
    assert counts / 400 == pytest.approx(np.full(10, 2 / 10), abs=0.08)


def test_the_channel_strata_are_the_ranks_of_the_channel_sizes_cut_in_equal_groups() -> None:
    sizes = pl.DataFrame(
        {
            "channel_id": ["d", "a", "c", "b", "e", "f"],
            CHANNEL_SIZE: [9, 1, 5, 5, 2, 20],
        }
    )
    strata = channel_strata(sizes, 3)
    assert dict(zip(strata["channel_id"], strata["stratum"], strict=True)) == {
        "a": 0,
        "e": 0,
        "b": 1,
        "c": 1,
        "d": 2,
        "f": 2,
    }


def test_assemble_wires_a_grouper_that_groups_exact_copies_and_translations() -> None:
    grouper = DuplicateGrouper.assemble(dedup_settings(), embedder(), torch.device("cpu"))
    frame = pl.DataFrame(
        [
            ("e1", E1, "en"),
            ("e1b", E1_SHOUTED, "en"),
            ("s1", S1, "es"),
            ("e2", E2, "en"),
            ("s2", S2, "es"),
        ],
        schema={"message_id": pl.String, "text": pl.String, "language": pl.String},
        orient="row",
    )
    groups = grouper.group(frame).groups
    assert dict(zip(groups["message_id"], groups["dup_group_id"], strict=True)) == {
        "e1": "e1",
        "e1b": "e1",
        "s1": "e1",
        "e2": "e2",
        "s2": "e2",
    }


class CountingScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.array([0.95 if "toxic" in text else 0.0 for text in texts], dtype=np.float32)


class NoNeighbours:
    name = Signal.NEIGHBOUR

    def score(self, batch: TextBatch) -> np.ndarray:
        return np.zeros(len(batch.raw), dtype=np.float32)


class SpanishOrEnglish:
    def confidences(self, text: str) -> Mapping[str, float]:
        return {"en": 0.9, "es": 0.1} if text.startswith("hello") else {"en": 0.1, "es": 0.9}


def raw_messages() -> pl.DataFrame:
    texts = [
        "toxic hello one",
        "hello fine",
        "toxic hola dos",
        "hola bien",
        "toxic hola tres",
        "bot output",
        "   ",
        "toxic hello four",
    ]
    return pl.DataFrame(
        {
            "message_id": [f"discord:1:{index}" for index in range(len(texts))],
            "source": ["s"] * len(texts),
            "platform": ["discord"] * len(texts),
            "channel_id": [f"discord:ch{index % 2}" for index in range(len(texts))],
            "parent_message_id": [None] * len(texts),
            "timestamp": [datetime(2025, 1, 1, tzinfo=UTC)] * len(texts),
            "text": texts,
            "is_bot": [False] * 5 + [True] + [False] * 2,
        },
        schema_overrides={
            "parent_message_id": pl.String,
            "timestamp": pl.Datetime("us", "UTC"),
        },
    )


PATTERN_SIGNALS = [
    LexiconSignal(set()),
    PatternSignal.threats(),
    PatternSignal.personal_data(),
    ScamSignal(set()),
]


class NoGuardScreen(TextScreen):
    def __init__(self) -> None:
        super().__init__(0, PATTERN_SIGNALS)

    def flags(self, texts: list[str]) -> np.ndarray:
        return np.zeros(len(texts), dtype=bool)

    def screen(self, texts: list[str]) -> ScreenedTexts:
        batch = TextBatch.of(texts)
        scores = {signal.name: signal.score(batch) for signal in PATTERN_SIGNALS}
        return ScreenedTexts(self.flags(texts), scores)


def stage(
    tmp_path: Path,
    scorer: CountingScorer,
    fingerprint: str = "f1",
    screen: TextScreen | None = None,
) -> MiningStage:
    miner = MessageMiner(
        [ToxicitySignal(scorer), NoNeighbours()],
        screen or TextScreen(0, PATTERN_SIGNALS),
        TierRule(TIERS),
        LanguageFilter(SpanishOrEnglish(), LANGUAGE),
    )
    toxicity = ToxicitySettings(
        model="org/m",
        revision="a" * 40,
        tokenizer_model="org/t",
        tokenizer_revision="b" * 40,
        converted_dir=tmp_path / "converted",
        batch_size=2,
        max_length=8,
        label_index=0,
        label_name="toxic",
    )
    return MiningStage(
        miner,
        MiningDesign(TIERS, np.random.default_rng(1)),
        MiningStore(tmp_path / "mining"),
        MiningProvenance(1, toxicity, TIERS, 0, 0, 0, fingerprint),
    )


def test_the_stage_counts_the_eligible_messages_per_stratum_and_language(tmp_path: Path) -> None:
    scorer = CountingScorer()
    pool = pl.Series("message_id", ["discord:1:0"])
    manifest = stage(tmp_path, scorer).run(raw_messages().lazy(), pool, 2, 3)
    assert (manifest.seen, manifest.scored) == (6, 6)
    cells = {(c.stratum, c.language): c.eligible for c in manifest.eligible}
    assert sum(cells.values()) == 6
    assert {language for _, language in cells} == {"en", "es"}
    store = MiningStore(tmp_path / "mining")
    candidates_frame = store.read_candidates()
    assert set(candidates_frame["language"]) <= {"en", "es"}
    mined = store.read_mined()
    assert "discord:1:0" not in mined["message_id"].to_list()
    assert mined.height == manifest.tiers["strong"].drawn


def test_a_rerun_resumes_from_the_chunk_checkpoints_without_scoring_again(tmp_path: Path) -> None:
    first = CountingScorer()
    pool = pl.Series("message_id", [], dtype=pl.String)
    stage(tmp_path, first).run(raw_messages().lazy(), pool, 2, 3)
    assert first.calls > 0
    second = CountingScorer()
    again = stage(tmp_path, second).run(raw_messages().lazy(), pool, 2, 3)
    assert second.calls == 0
    assert again.scored == 6


def test_another_fingerprint_discards_the_checkpoints(tmp_path: Path) -> None:
    pool = pl.Series("message_id", [], dtype=pl.String)
    stage(tmp_path, CountingScorer(), "f1").run(raw_messages().lazy(), pool, 2, 3)
    other = CountingScorer()
    stage(tmp_path, other, "f2").run(raw_messages().lazy(), pool, 2, 3)
    assert other.calls > 0


def flagged_messages() -> pl.DataFrame:
    return (
        raw_messages()
        .head(2)
        .with_columns(pl.Series("text", ["hello toxic child porn", "hello toxic and fine"]))
    )


def test_a_selected_message_the_guard_flags_stops_the_stage_with_a_count_only_error(
    tmp_path: Path,
) -> None:
    pool = pl.Series("message_id", [], dtype=pl.String)
    permissive = stage(tmp_path, CountingScorer(), screen=NoGuardScreen())
    permissive.run(flagged_messages().lazy(), pool, 2, 3)
    with pytest.raises(MinorContentError, match=r"^1 of the 2 selected messages") as raised:
        stage(tmp_path, CountingScorer()).run(flagged_messages().lazy(), pool, 2, 3)
    assert "child" not in str(raised.value)


def test_the_guard_version_follows_the_patterns_and_tables_of_the_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = guard_version()
    assert guard_version() == before
    monkeypatch.setattr(fingerprint_module, "THREAT_PATTERNS", (re.compile("x"),))
    assert guard_version() != before
    monkeypatch.undo()
    monkeypatch.setattr(fingerprint_module, "CONFUSABLES", {ord("0"): "o"})
    assert guard_version() != before
    monkeypatch.undo()
    assert guard_version() == before


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GUARD_CODE_VERSION", 3),
        ("FORMAT_CATEGORY", "Zz"),
        ("MARK_CATEGORY", "Zz"),
        ("DIGIT_CATEGORY", "Zz"),
        ("LETTER_CATEGORY_PREFIX", "Zz"),
        ("REQUEST_WINDOW_TOKENS", 9),
        ("CP_TERM_PATTERN", re.compile("cp2")),
        ("CP_NUMBER_PATTERN", re.compile("x")),
        ("SPACES_PATTERN", re.compile("x")),
        ("REQUEST_PERSON_AGE_PATTERN", re.compile("x")),
        ("REQUEST_GENERIC_AGE_PATTERN", re.compile("x")),
        ("REQUEST_NEAR_CP_PATTERN", re.compile("x")),
        ("REQUEST_CORE_PATTERN", re.compile("x")),
        ("PERSON_AGE_PATTERN", re.compile("x")),
        ("GENERIC_PERSON_AGE_PATTERN", re.compile("x")),
        ("DE_AGE_PATTERN", re.compile("x")),
        ("WORD_AGE_PATTERN", re.compile("x")),
        ("AGE_PATTERN", re.compile("x")),
        ("SPACED_AGE_PATTERN", re.compile("x")),
        ("DIRECT_CORE_PATTERN", re.compile("x")),
        ("SEXUAL_CORE_PATTERN", re.compile("x")),
        ("LETTER_CONFUSABLES", {ord("a"): "b"}),
    ],
)
def test_the_guard_version_follows_every_part_of_the_guard(
    monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    before = guard_version()
    monkeypatch.setattr(fingerprint_module, name, value)
    assert guard_version() != before
