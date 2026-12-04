from collections.abc import Mapping

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import PairLabel
from banhammer.training_data import LabelOrigin, LeftOutReason, PairLabelResolver, ResolvedLabels
from training_data_scenario import (
    default_labels,
    failed_lead_label,
    human_label,
    labels_of,
    lead_label,
    pair_id,
)

PASS_PAIR = pair_id("alpha", 1, 0)
HIT_PAIR = pair_id("alpha", 1, 1)
CITED = ("alpha-01",)


def resolve(
    labels: Mapping[str, PairLabel] | None = None,
    human: Mapping[str, HumanVerdictLabel] | None = None,
    pair_ids: list[str] | None = None,
) -> ResolvedLabels:
    silver = labels_of(default_labels() if labels is None else labels)
    wanted = [PASS_PAIR, HIT_PAIR] if pair_ids is None else pair_ids
    return PairLabelResolver(silver, {} if human is None else human).resolve(
        pl.Series("pair_id", wanted)
    )


def by_pair(frame: pl.DataFrame) -> dict[str, dict[str, object]]:
    return {row["pair_id"]: row for row in frame.iter_rows(named=True)}


def test_a_pair_takes_the_label_of_the_lead_model() -> None:
    resolved = resolve()
    hit = by_pair(resolved.labels)[HIT_PAIR]
    assert (hit["verdict"], hit["severity"], hit["rule_ids"]) == ("V1", 1, ["alpha-01"])
    assert hit["label_origin"] == LabelOrigin.LEAD.value
    assert resolved.unlabelled.height == 0


def test_a_pair_with_no_hit_is_a_pass_with_severity_zero_and_no_rule() -> None:
    passed = by_pair(resolve().labels)[PASS_PAIR]
    assert (passed["verdict"], passed["severity"], passed["rule_ids"]) == ("V0", 0, [])


def test_a_pair_the_lead_failed_is_left_out_and_is_never_a_pass() -> None:
    labels = default_labels() | {HIT_PAIR: failed_lead_label(HIT_PAIR, CITED)}
    resolved = resolve(labels)
    assert HIT_PAIR not in by_pair(resolved.labels)
    assert by_pair(resolved.unlabelled)[HIT_PAIR]["reason"] == LeftOutReason.LEAD_FAILED.value


def test_a_pair_with_no_label_row_is_left_out_as_unlabelled() -> None:
    labels = {pair: label for pair, label in default_labels().items() if pair != HIT_PAIR}
    resolved = resolve(labels)
    assert by_pair(resolved.unlabelled)[HIT_PAIR]["reason"] == LeftOutReason.NO_LABEL.value
    assert PASS_PAIR in by_pair(resolved.labels)


def test_the_owners_label_overrides_the_lead_for_the_same_pair() -> None:
    owner = human_label(HIT_PAIR, Verdict.V2, 3, ("alpha-02",))
    resolved = resolve(human={HIT_PAIR: owner})
    hit = by_pair(resolved.labels)[HIT_PAIR]
    assert (hit["verdict"], hit["severity"], hit["rule_ids"]) == ("V2", 3, ["alpha-02"])
    assert hit["label_origin"] == LabelOrigin.HUMAN.value
    assert resolved.labels.height == 2
    assert (resolved.human_labelled, resolved.human_disagreements) == (1, 1)


def test_an_owner_label_with_the_same_verdict_is_no_disagreement() -> None:
    owner = human_label(HIT_PAIR, Verdict.V1, 2, CITED)
    resolved = resolve(human={HIT_PAIR: owner})
    assert by_pair(resolved.labels)[HIT_PAIR]["severity"] == 2
    assert (resolved.human_labelled, resolved.human_disagreements) == (1, 0)


def test_a_skipped_owner_label_changes_nothing() -> None:
    resolved = resolve(human={HIT_PAIR: human_label(HIT_PAIR, None)})
    hit = by_pair(resolved.labels)[HIT_PAIR]
    assert hit["label_origin"] == LabelOrigin.LEAD.value
    assert resolved.human_labelled == 0


def test_an_owner_label_gives_a_label_to_a_pair_the_lead_failed() -> None:
    labels = default_labels() | {HIT_PAIR: failed_lead_label(HIT_PAIR, CITED)}
    resolved = resolve(labels, {HIT_PAIR: human_label(HIT_PAIR, Verdict.V0, 0)})
    assert by_pair(resolved.labels)[HIT_PAIR]["label_origin"] == LabelOrigin.HUMAN.value
    assert resolved.unlabelled.height == 0
    assert (resolved.human_labelled, resolved.human_disagreements) == (1, 0)


def test_an_owner_label_for_a_pair_outside_the_pool_is_counted_and_not_used() -> None:
    owner = human_label("alpha|elsewhere", Verdict.V1, 1, CITED)
    resolved = resolve(human={"alpha|elsewhere": owner})
    assert resolved.human_without_pair == 1
    assert resolved.human_labelled == 0
    assert resolved.labels.height == 2


def test_a_repeated_pair_id_is_resolved_once() -> None:
    resolved = resolve(pair_ids=[HIT_PAIR, HIT_PAIR, PASS_PAIR])
    assert sorted(resolved.labels["pair_id"].to_list()) == [PASS_PAIR, HIT_PAIR]


def test_the_lead_label_of_a_replaced_pair_is_not_kept_beside_the_owners() -> None:
    labels = default_labels() | {HIT_PAIR: lead_label(HIT_PAIR, Verdict.V3, 3, CITED)}
    resolved = resolve(labels, {HIT_PAIR: human_label(HIT_PAIR, Verdict.V0, 0)})
    assert resolved.labels.filter(pl.col("pair_id") == HIT_PAIR).height == 1
