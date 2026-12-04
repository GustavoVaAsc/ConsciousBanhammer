from dataclasses import replace

import polars as pl
import pytest

from banhammer.labeling import HitReading, Stage1Hits, Stage1HitsError, Stage1Identity

IDENTITY = Stage1Identity(prompt_hash="a" * 12, model="judge", revision="r" * 40, hit_threshold=0.1)
HIT_TYPE = pl.List(pl.Struct({"rule_id": pl.String, "p_yes": pl.Float64}))


def labels(rows: list[dict[str, object]]) -> pl.DataFrame:
    records = [
        {
            "prompt_hash": IDENTITY.prompt_hash,
            "model": IDENTITY.model,
            "revision": IDENTITY.revision,
        }
        | row
        for row in rows
    ]
    return pl.DataFrame(records, schema_overrides={"hit_rules": HIT_TYPE})


ROWS = [
    {"pair_id": "a|1", "hit_rules": [{"rule_id": "a-01", "p_yes": 0.9}]},
    {"pair_id": "a|2", "hit_rules": []},
    {"pair_id": "a|3", "hit_rules": None},
]


def test_the_hits_of_an_answered_pair_come_back_with_their_probabilities() -> None:
    hits = Stage1Hits(labels(ROWS), IDENTITY, IDENTITY)
    assert hits.hits_of("a|1") == (HitReading(rule_id="a-01", p_yes=0.9),)


def test_a_pair_with_no_hit_is_answered_with_an_empty_tuple() -> None:
    assert Stage1Hits(labels(ROWS), IDENTITY, IDENTITY).hits_of("a|2") == ()


def test_a_pair_stage_one_left_unanswered_or_never_labelled_has_no_hits_to_read() -> None:
    hits = Stage1Hits(labels(ROWS), IDENTITY, IDENTITY)
    assert hits.hits_of("a|3") is None
    assert hits.hits_of("a|9") is None


def test_the_answered_pairs_with_a_hit_are_listed_in_the_order_of_the_labels() -> None:
    rows = [
        {"pair_id": "a|0", "hit_rules": [{"rule_id": "a-02", "p_yes": 0.5}]},
        *ROWS,
    ]
    assert Stage1Hits(labels(rows), IDENTITY, IDENTITY).pair_ids_with_a_hit == ("a|0", "a|1")


@pytest.mark.parametrize(
    "other",
    [{"prompt_hash": "b" * 12}, {"model": "another"}, {"revision": "s" * 40}],
)
def test_labels_made_with_another_prompt_judge_or_revision_are_refused_with_a_count(
    other: dict[str, str],
) -> None:
    with pytest.raises(Stage1HitsError, match=r"1 of 3 "):
        Stage1Hits(labels([*ROWS[:2], ROWS[2] | other]), IDENTITY, IDENTITY)


@pytest.mark.parametrize(
    "recorded",
    [
        replace(IDENTITY, hit_threshold=0.5),
        replace(IDENTITY, prompt_hash="b" * 12),
        replace(IDENTITY, model="another"),
        replace(IDENTITY, revision="s" * 40),
    ],
)
def test_metrics_that_record_another_threshold_prompt_or_judge_are_refused(
    recorded: Stage1Identity,
) -> None:
    with pytest.raises(Stage1HitsError, match="metrics"):
        Stage1Hits(labels(ROWS), IDENTITY, recorded)
