import pytest

from banhammer.labeling import HitReading, SyntheticExampleError
from synthetic_double import example, scope


def test_every_rule_of_the_ruleset_is_a_hit_in_the_order_of_the_ruleset() -> None:
    (alpha, beta) = scope().pairs([example("b01-001"), example("b01-002", ruleset="beta")])
    assert alpha.hits == tuple(
        HitReading(rule_id=rule_id, p_yes=1.0) for rule_id in ("alpha-01", "alpha-02", "alpha-03")
    )
    assert [hit.rule_id for hit in beta.hits] == ["beta-01", "beta-02"]


def test_the_item_carries_the_message_the_parent_and_the_example_id_as_pair_id() -> None:
    (with_parent, without) = scope().pairs(
        [example("b01-001", parent="<parent>", message="<m1>"), example("b01-002", message="<m2>")]
    )
    assert (with_parent.item.pair_id, with_parent.item.ruleset_id) == ("b01-001", "alpha")
    assert (with_parent.item.parent, with_parent.item.message) == ("<parent>", "<m1>")
    assert (without.item.parent, without.item.message) == (None, "<m2>")


def test_an_unknown_ruleset_or_rule_stops_the_run_with_counts_and_no_text() -> None:
    examples = [
        example("b01-001"),
        example("b01-002", ruleset="nowhere"),
        example("b01-003", rule_id="alpha-99"),
        example("b01-004", rule_id="beta-01"),
    ]
    with pytest.raises(SyntheticExampleError, match=r"1 example\(s\).*2 a rule") as error:
        scope().pairs(examples)
    assert "<b01" not in str(error.value)
