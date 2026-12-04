import numpy as np
import pytest

from banhammer.labeling import PairScope, StepAIncompleteError
from stepb_double import items_frame, stage1_hits

TEXTS = {f"alpha|m{n}": f"<t{n}>" for n in range(1, 7)}
HITS = {
    "alpha|m1": ["alpha-01"],
    "alpha|m2": [],
    "alpha|m3": ["alpha-01", "alpha-02"],
    "alpha|m4": ["alpha-02"],
    "alpha|m5": ["alpha-03"],
    "alpha|m6": [],
}


def scope(limit: int | None, seed: int = 0) -> PairScope:
    return PairScope(limit, np.random.default_rng(seed))


def test_a_full_run_takes_every_pair_in_order_with_the_hits_stage_one_found() -> None:
    chosen = scope(None).select(items_frame(TEXTS), stage1_hits(HITS))
    assert [pair.item.pair_id for pair in chosen] == list(TEXTS)
    assert [[hit.rule_id for hit in pair.hits] for pair in chosen][:3] == [
        ["alpha-01"],
        [],
        ["alpha-01", "alpha-02"],
    ]
    assert chosen[0].item.message == "<t1>"


def test_a_full_run_stops_with_a_count_when_stage_one_has_no_answer_for_a_pair() -> None:
    hits = HITS | {"alpha|m2": None} | {"alpha|m4": None}
    with pytest.raises(StepAIncompleteError, match=r"2 of 6 pairs") as error:
        scope(None).select(items_frame(TEXTS), stage1_hits(hits))
    assert "<t" not in str(error.value)
    assert "labeling_stage1" in str(error.value)


def test_a_pair_the_stage_one_labels_do_not_have_at_all_is_a_missing_answer_too() -> None:
    hits = {pair_id: rules for pair_id, rules in HITS.items() if pair_id != "alpha|m6"}
    with pytest.raises(StepAIncompleteError, match=r"1 of 6 pairs"):
        scope(None).select(items_frame(TEXTS), stage1_hits(hits))


def test_a_smoke_run_draws_only_pairs_with_a_hit_by_seed_and_keeps_their_order() -> None:
    chosen = scope(3, seed=7).select(items_frame(TEXTS), stage1_hits(HITS))
    ids = [pair.item.pair_id for pair in chosen]
    assert len(ids) == 3
    assert set(ids) <= {"alpha|m1", "alpha|m3", "alpha|m4", "alpha|m5"}
    assert ids == sorted(ids)
    assert all(pair.hits for pair in chosen)
    again = scope(3, seed=7).select(items_frame(TEXTS), stage1_hits(HITS))
    assert [pair.item.pair_id for pair in again] == ids


def test_a_smoke_run_does_not_need_stage_one_to_have_answered_every_pair() -> None:
    hits = HITS | {"alpha|m2": None, "alpha|m6": None}
    chosen = scope(2).select(items_frame(TEXTS), stage1_hits(hits))
    assert len(chosen) == 2


def test_a_smoke_limit_above_the_pairs_with_a_hit_takes_all_of_them() -> None:
    chosen = scope(50).select(items_frame(TEXTS), stage1_hits(HITS))
    assert [pair.item.pair_id for pair in chosen] == [
        "alpha|m1",
        "alpha|m3",
        "alpha|m4",
        "alpha|m5",
    ]
