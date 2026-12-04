import numpy as np

from banhammer.core.constants import Verdict
from banhammer.labeling import PairLabel, SpotCheckGroup, SpotCheckQueue, StepBFailure, pass_label


def label(
    pair_id: str,
    lead: tuple[Verdict, int] | None,
    second: tuple[Verdict, int] | None,
    hits: tuple[str, ...] = ("alpha-01", "alpha-02"),
    second_rule: str = "alpha-01",
) -> PairLabel:
    def rules(answer: tuple[Verdict, int] | None, rule: str) -> tuple[str, ...] | None:
        return None if answer is None else (() if answer[0] is Verdict.V0 else (rule,))

    return PairLabel(
        pair_id=pair_id,
        hit_rule_ids=hits,
        verdict=None if lead is None else lead[0],
        severity=None if lead is None else lead[1],
        rule_ids=rules(lead, "alpha-01"),
        lead_failure=StepBFailure.FAILED if lead is None else None,
        second_verdict=None if second is None else second[0],
        second_severity=None if second is None else second[1],
        second_rule_ids=rules(second, second_rule),
        second_failure=StepBFailure.FAILED if second is None else None,
        agree=None if lead is None or second is None else lead[0] is second[0],
    )


V0, V1, V2, V3 = (Verdict.V0, 0), (Verdict.V1, 1), (Verdict.V2, 2), (Verdict.V3, 3)


def queue(size: int, seed: int = 0) -> SpotCheckQueue:
    return SpotCheckQueue(size, np.random.default_rng(seed))


def test_the_disagreements_come_first_the_widest_gap_first() -> None:
    labels = [
        label("a|1", V1, V2),
        label("a|2", V0, V3),
        label("a|3", V1, V1),
        label("a|4", V3, V1),
    ]
    items = queue(0).build(labels)
    assert [item.pair_id for item in items] == ["a|2", "a|4", "a|1"]
    assert {item.group for item in items} == {SpotCheckGroup.DISAGREE}
    assert [item.rank for item in items] == [1, 2, 3]


def test_equal_gaps_are_ordered_by_the_severity_gap_and_then_by_pair_id() -> None:
    labels = [
        label("a|3", (Verdict.V1, 1), (Verdict.V2, 1)),
        label("a|2", (Verdict.V1, 1), (Verdict.V2, 3)),
        label("a|1", (Verdict.V1, 1), (Verdict.V2, 1)),
    ]
    assert [item.pair_id for item in queue(0).build(labels)] == ["a|2", "a|1", "a|3"]


def test_a_seeded_sample_of_agreed_pairs_follows_the_disagreements() -> None:
    agreed = [label(f"a|{n}", V1, V1) for n in range(10)]
    items = queue(4).build([label("b|1", V0, V1), *agreed])
    assert [item.group for item in items] == [SpotCheckGroup.DISAGREE] + [SpotCheckGroup.AGREE] * 4
    assert items[0].pair_id == "b|1"
    assert [item.rank for item in items] == [1, 2, 3, 4, 5]
    drawn = [item.pair_id for item in items[1:]]
    assert len(set(drawn)) == 4
    assert set(drawn) <= {f"a|{n}" for n in range(10)}


def test_the_same_seed_draws_the_same_sample_and_another_seed_another() -> None:
    labels = [label(f"a|{n}", V1, V1) for n in range(40)]
    first = [item.pair_id for item in queue(5, seed=1).build(labels)]
    again = [item.pair_id for item in queue(5, seed=1).build(labels)]
    other = [item.pair_id for item in queue(5, seed=2).build(labels)]
    assert first == again
    assert first != other


def test_a_sample_larger_than_the_agreed_pairs_takes_all_of_them_and_zero_takes_none() -> None:
    labels = [label(f"a|{n}", V1, V1) for n in range(3)]
    assert len(queue(10).build(labels)) == 3
    assert queue(0).build(labels) == ()


def test_a_pair_with_no_hit_or_only_a_failed_second_opinion_is_not_in_the_queue() -> None:
    labels = [pass_label("a|1"), label("a|3", V1, None), label("a|4", V1, V1)]
    items = queue(10).build(labels)
    assert [item.pair_id for item in items] == ["a|4"]


def test_the_order_is_verdict_disagreements_then_detail_then_unlabelled_then_the_sample() -> None:
    labels = [
        label("a|1", V1, V1),
        label("a|2", None, V1),
        label("a|3", V1, V1, second_rule="alpha-02"),
        label("a|4", V0, V2),
        label("a|5", (Verdict.V1, 1), (Verdict.V1, 2)),
        label("a|6", None, None),
        pass_label("a|7"),
    ]
    items = queue(5).build(labels)
    assert [(item.pair_id, item.group) for item in items] == [
        ("a|4", SpotCheckGroup.DISAGREE),
        ("a|5", SpotCheckGroup.DETAIL_DIFFERS),
        ("a|3", SpotCheckGroup.DETAIL_DIFFERS),
        ("a|2", SpotCheckGroup.UNLABELLED),
        ("a|6", SpotCheckGroup.UNLABELLED),
        ("a|1", SpotCheckGroup.AGREE),
    ]
    assert [item.rank for item in items] == [1, 2, 3, 4, 5, 6]


def test_pairs_with_another_severity_or_rule_are_never_sampled_as_agreed() -> None:
    labels = [
        label("a|1", (Verdict.V1, 1), (Verdict.V1, 2)),
        label("a|2", V1, V1, second_rule="alpha-02"),
    ]
    items = queue(10).build(labels)
    assert {item.group for item in items} == {SpotCheckGroup.DETAIL_DIFFERS}


def test_a_lead_failure_is_queued_even_when_no_sample_is_asked_for() -> None:
    items = queue(0).build([label("a|1", None, V1)])
    assert [(item.pair_id, item.group) for item in items] == [("a|1", SpotCheckGroup.UNLABELLED)]


def test_the_queue_holds_pair_ids_and_ranks_only() -> None:
    (item,) = queue(1).build([label("a|1", V1, V1)])
    assert set(item.model_dump()) == {"pair_id", "group", "rank"}
