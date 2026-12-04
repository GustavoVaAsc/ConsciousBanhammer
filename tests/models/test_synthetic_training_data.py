from pathlib import Path

import numpy as np
import pytest

from banhammer.core.constants import Verdict
from banhammer.models.constants import ExampleRole
from banhammer.models.errors import TrainingDataError
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.training_records import TrainingData
from banhammer.models.training_store import TrainingDataStore
from models_tiny import WORD_COUNT, word

VOCABULARY = tuple(word(index) for index in range(WORD_COUNT))


def build(seed: int = 0, **changes: float) -> TrainingData:
    spec = SyntheticSpec(**changes)
    return SyntheticTrainingData(VOCABULARY, np.random.default_rng(seed)).build(spec)


def test_the_data_is_a_valid_long_format_cross_validation() -> None:
    data = build()
    assert data.folds == (1, 2, 3)
    for fold in data.folds:
        rows = data.fold(fold)
        assert rows.train
        assert rows.test
        assert {item.ruleset_id for item in rows.test if item.ruleset_heldout}
        assert not {item.ruleset_id for item in rows.train} & {
            item.ruleset_id for item in rows.test if item.ruleset_heldout
        }


def test_every_pair_is_tested_in_exactly_one_fold() -> None:
    data = build()
    tested = [item.pair_id for item in data.examples if item.role is ExampleRole.TEST]
    assert len(tested) == len(set(tested))
    assert set(tested) == {item.pair_id for item in data.examples}


def test_a_label_follows_the_trigger_words_of_the_message() -> None:
    data = build()
    rulesets = {ruleset.ruleset_id: ruleset for ruleset in data.rulesets}
    for item in data.examples:
        words = set(item.message.text.split())
        hits = tuple(
            entry.rule_id for entry in rulesets[item.ruleset_id].rules if entry.item.text in words
        )
        assert set(hits) == set(item.rule_ids)
        assert (item.verdict is Verdict.V0) == (not hits)


def test_the_same_seed_gives_the_same_data_and_another_seed_gives_other_data() -> None:
    assert build(seed=3) == build(seed=3)
    assert build(seed=3) != build(seed=4)


def test_negatives_are_kept_with_their_inclusion_probability() -> None:
    thinned = build(negative_inclusion=0.25)
    assert len(thinned.examples) < len(build().examples)
    for item in thinned.examples:
        expected = 1.0 if item.verdict is not Verdict.V0 else 0.25
        assert item.inclusion_probability == expected
        assert item.weight == pytest.approx(1 / expected)


def test_a_vocabulary_too_small_for_the_triggers_is_rejected() -> None:
    generator = SyntheticTrainingData(VOCABULARY[:6], np.random.default_rng(0))
    with pytest.raises(TrainingDataError, match="vocabulary"):
        generator.build(SyntheticSpec())


def test_the_files_of_the_store_round_trip_the_data(tmp_path: Path) -> None:
    data = build()
    store = TrainingDataStore()
    store.write(data, tmp_path / "data")
    assert store.read(tmp_path / "data") == data
