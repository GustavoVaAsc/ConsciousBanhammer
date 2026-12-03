import datetime
import logging
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from banhammer.rules.canonicalizer import CanonicalizationResult, Canonicalizer
from banhammer.rules.constants import ClusterResolution, PairOutcome
from banhammer.rules.corpus import RuleCorpus
from banhammer.rules.errors import CanonicalizationError, ReviewDecisionError
from banhammer.rules.geometry import cluster_diameter
from banhammer.rules.records import ScoredPair
from banhammer.rules.review import EntailmentDecision, ReviewDecisions, SplitDecision
from banhammer.rules.settings import RulesSettings
from embedder_double import FakeEmbedder
from rule_corpus_builders import make_rule, make_ruleset

SETTINGS = RulesSettings.model_validate(
    {
        "rulesets_dir": "in",
        "output_dir": "out",
        "review_dir": "review",
        "neighbours_k": 5,
        "neighbours_min_cosine": 0.5,
        "neighbours_chunk_size": 4,
        "entail_high": 0.8,
        "entail_low": 0.2,
        "diameter_max": 0.5,
        "saturation_step": 1,
        "nli": {"model": "org/nli", "revision": "ab" * 20, "batch_size": 2, "max_length": 64},
    }
)
NO_DECISIONS = ReviewDecisions(entailment=(), splits=())


def at_angle(degrees: float) -> list[float]:
    radians = math.radians(degrees)
    return [math.cos(radians), math.sin(radians)]


def ruleset_id_of(rule_id: str) -> str:
    return rule_id.removesuffix("-1")


def corpus_of(names: list[str]) -> RuleCorpus:
    return RuleCorpus(
        rulesets=tuple(
            make_ruleset(
                ruleset_id_of(name),
                [(name, f"text {ruleset_id_of(name)}")],
                harvest_date=datetime.date(2026, 11, 1 + index),
            )
            for index, name in enumerate(names)
        )
    )


def embedder_for(angles: dict[str, float]) -> FakeEmbedder:
    return FakeEmbedder(
        {f"text {ruleset_id_of(name)}": at_angle(angle) for name, angle in angles.items()}
    )


def pair(a: str, b: str, outcome: PairOutcome = PairOutcome.EDGE) -> ScoredPair:
    high, low = (0.95, 0.05)
    forward, backward = {
        PairOutcome.EDGE: (high, high),
        PairOutcome.NO_EDGE: (low, low),
        PairOutcome.REVIEW: (high, low),
    }[outcome]
    return ScoredPair(
        rule_a=a, rule_b=b, cosine=0.9, p_entail_ab=forward, p_entail_ba=backward, outcome=outcome
    )


def run(
    angles: dict[str, float],
    pairs: list[ScoredPair],
    decisions: ReviewDecisions = NO_DECISIONS,
    settings: RulesSettings = SETTINGS,
) -> tuple[CanonicalizationResult, RuleCorpus]:
    corpus = corpus_of(list(angles))
    return Canonicalizer(embedder_for(angles), settings).canonicalize(
        corpus, pairs, decisions
    ), corpus


def members(result: CanonicalizationResult) -> list[tuple[str, ...]]:
    return [cluster.rule_ids for cluster in result.clusters]


def test_edges_merge_rules_and_every_rule_lands_in_one_cluster() -> None:
    result, _ = run({"a-1": 0, "b-1": 5, "c-1": 90}, [pair("a-1", "b-1")])
    assert members(result) == [("a-1", "b-1"), ("c-1",)]
    assert [cluster.cluster_id for cluster in result.clusters] == ["c-a-1", "c-c-1"]
    assert result.is_final


def test_rules_chain_through_edges_into_one_cluster() -> None:
    result, _ = run({"a-1": 0, "b-1": 5, "c-1": 10}, [pair("a-1", "b-1"), pair("b-1", "c-1")])
    assert members(result) == [("a-1", "b-1", "c-1")]


def test_pairs_without_an_edge_do_not_merge() -> None:
    result, _ = run({"a-1": 0, "b-1": 5}, [pair("a-1", "b-1", PairOutcome.NO_EDGE)])
    assert members(result) == [("a-1",), ("b-1",)]


def test_an_accepted_review_pair_becomes_an_edge_and_a_rejected_one_does_not() -> None:
    queued = [pair("a-1", "b-1", PairOutcome.REVIEW), pair("a-1", "c-1", PairOutcome.REVIEW)]
    decisions = ReviewDecisions(
        entailment=(
            EntailmentDecision(rule_a="a-1", rule_b="b-1", accept=True),
            EntailmentDecision(rule_a="a-1", rule_b="c-1", accept=False),
        ),
        splits=(),
    )
    result, _ = run({"a-1": 0, "b-1": 5, "c-1": 10}, queued, decisions)
    assert members(result) == [("a-1", "b-1"), ("c-1",)]
    assert result.pending_pairs == ()


def test_an_undecided_review_pair_leaves_canonicalization_pending() -> None:
    queued = pair("a-1", "b-1", PairOutcome.REVIEW)
    result, _ = run({"a-1": 0, "b-1": 5}, [queued])
    assert result.pending_pairs == (queued,)
    assert not result.is_final
    assert (result.clusters, result.pending_clusters, result.saturation) == ((), (), ())


def test_a_decided_pair_that_is_queued_again_is_applied_without_review() -> None:
    decisions = ReviewDecisions(
        entailment=(EntailmentDecision(rule_a="a-1", rule_b="b-1", accept=True),), splits=()
    )
    first, _ = run({"a-1": 0, "b-1": 5}, [pair("a-1", "b-1", PairOutcome.EDGE)], decisions)
    again, _ = run({"a-1": 0, "b-1": 5}, [pair("a-1", "b-1", PairOutcome.REVIEW)], decisions)
    assert members(first) == members(again) == [("a-1", "b-1")]
    assert again.pending_pairs == ()


def test_an_accepted_decision_outside_the_candidates_merges_its_rules(
    caplog: pytest.LogCaptureFixture,
) -> None:
    decisions = ReviewDecisions(
        entailment=(EntailmentDecision(rule_a="a-1", rule_b="c-1", accept=True),), splits=()
    )
    angles = {"a-1": 0, "b-1": 5, "c-1": 10}
    with caplog.at_level(logging.INFO):
        result, _ = run(angles, [pair("a-1", "b-1", PairOutcome.EDGE)], decisions)
        alone, _ = run(angles, [], decisions)
    assert members(result) == [("a-1", "b-1", "c-1")]
    assert members(alone) == [("a-1", "c-1"), ("b-1",)]
    assert "1 accepted decision(s) applied for pairs that are not queued" in caplog.text
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
    assert "'a-1'" not in caplog.text


def test_a_rejected_decision_outside_the_candidates_is_ignored_and_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    decisions = ReviewDecisions(
        entailment=(EntailmentDecision(rule_a="a-1", rule_b="c-1", accept=False),), splits=()
    )
    angles = {"a-1": 0, "b-1": 5, "c-1": 10}
    with caplog.at_level(logging.INFO):
        result, _ = run(angles, [], decisions)
    assert members(result) == [("a-1",), ("b-1",), ("c-1",)]
    (warning,) = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert warning.getMessage().startswith("1 rejected decision(s) not applied: 1 for pairs that")
    assert "accepted decision(s) applied" not in caplog.text
    assert "'a-1'" not in caplog.text


def test_an_accepted_decision_on_a_no_edge_candidate_merges_its_rules(
    caplog: pytest.LogCaptureFixture,
) -> None:
    decisions = ReviewDecisions(
        entailment=(EntailmentDecision(rule_a="a-1", rule_b="b-1", accept=True),), splits=()
    )
    with caplog.at_level(logging.INFO):
        result, _ = run({"a-1": 0, "b-1": 5}, [pair("a-1", "b-1", PairOutcome.NO_EDGE)], decisions)
    assert members(result) == [("a-1", "b-1")]
    assert "1 accepted decision(s) applied" in caplog.text
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_a_rejected_decision_on_a_settled_candidate_pair_is_counted_not_applied(
    caplog: pytest.LogCaptureFixture,
) -> None:
    decisions = ReviewDecisions(
        entailment=(EntailmentDecision(rule_a="a-1", rule_b="b-1", accept=False),), splits=()
    )
    with caplog.at_level(logging.INFO):
        result, _ = run({"a-1": 0, "b-1": 5}, [pair("a-1", "b-1", PairOutcome.EDGE)], decisions)
    assert members(result) == [("a-1", "b-1")]
    assert "0 for pairs that left the candidates, 1 for pairs that are now" in caplog.text


def test_an_accepted_decision_may_merge_two_rules_of_the_same_ruleset() -> None:
    corpus = RuleCorpus(rulesets=(make_ruleset("a", [("a-1", "text a"), ("a-2", "text a-2")]),))
    decisions = ReviewDecisions(
        entailment=(EntailmentDecision(rule_a="a-1", rule_b="a-2", accept=True),), splits=()
    )
    embedder = FakeEmbedder({"text a": at_angle(0), "text a-2": at_angle(5)})
    result = Canonicalizer(embedder, SETTINGS).canonicalize(corpus, [], decisions)
    assert members(result) == [("a-1", "a-2")]


def test_pairs_naming_unknown_rules_are_rejected() -> None:
    with pytest.raises(CanonicalizationError, match="ghost"):
        run({"a-1": 0}, [pair("a-1", "ghost")])


def test_a_chain_whose_ends_are_far_apart_goes_to_split_review() -> None:
    result, _ = run({"a-1": 0, "b-1": 45, "c-1": 90}, [pair("a-1", "b-1"), pair("b-1", "c-1")])
    assert not result.is_final
    (flagged,) = result.pending_clusters
    assert flagged.rule_ids == ("a-1", "b-1", "c-1")
    assert flagged.resolution is ClusterResolution.PENDING
    assert flagged.diameter == pytest.approx(1.0)
    assert result.clusters == ()


def test_a_cluster_at_exactly_the_diameter_limit_passes() -> None:
    angles = {"a-1": 0.0, "b-1": 30.0}
    exact = cluster_diameter(embedder_for(angles).encode(["text a", "text b"]))
    result, _ = run(
        angles, [pair("a-1", "b-1")], settings=SETTINGS.model_copy(update={"diameter_max": exact})
    )
    (cluster,) = result.clusters
    assert cluster.resolution is ClusterResolution.AUTO
    assert cluster.diameter == pytest.approx(exact, abs=1e-6)
    tighter = SETTINGS.model_copy(update={"diameter_max": exact - 1e-6})
    flagged, _ = run(angles, [pair("a-1", "b-1")], settings=tighter)
    assert len(flagged.pending_clusters) == 1


def test_keeping_a_flagged_cluster_whole_records_the_decision() -> None:
    decisions = ReviewDecisions(
        entailment=(), splits=(SplitDecision(cluster_id="c-a-1", groups=(("a-1", "b-1", "c-1"),)),)
    )
    result, _ = run(
        {"a-1": 0, "b-1": 45, "c-1": 90}, [pair("a-1", "b-1"), pair("b-1", "c-1")], decisions
    )
    (cluster,) = result.clusters
    assert cluster.resolution is ClusterResolution.KEPT
    assert cluster.diameter == pytest.approx(1.0)
    assert result.is_final


def test_splitting_a_flagged_cluster_makes_one_cluster_per_group() -> None:
    decisions = ReviewDecisions(
        entailment=(),
        splits=(SplitDecision(cluster_id="c-a-1", groups=(("c-1",), ("a-1", "b-1"))),),
    )
    result, corpus = run(
        {"a-1": 0, "b-1": 45, "c-1": 90}, [pair("a-1", "b-1"), pair("b-1", "c-1")], decisions
    )
    assert members(result) == [("a-1", "b-1"), ("c-1",)]
    assert [c.resolution for c in result.clusters] == [ClusterResolution.SPLIT] * 2
    assert [c.cluster_id for c in result.clusters] == ["c-a-1", "c-c-1"]
    assert result.clusters[0].diameter == pytest.approx(1 - math.cos(math.radians(45)))
    assert result.saturation[-1].cluster_count == 2
    assert result.saturation[-1].rule_count == len(corpus.rule_ids)


def test_clusters_stay_ordered_by_id_when_a_split_interleaves_with_others() -> None:
    decisions = ReviewDecisions(
        entailment=(),
        splits=(SplitDecision(cluster_id="c-a-1", groups=(("a-1", "b-1"), ("c-1",))),),
    )
    angles = {"a-1": 0, "b-1": 45, "c-1": 90, "bb-1": 200}
    result, _ = run(angles, [pair("a-1", "b-1"), pair("b-1", "c-1")], decisions)
    assert [cluster.cluster_id for cluster in result.clusters] == ["c-a-1", "c-bb-1", "c-c-1"]


def test_a_split_decision_must_partition_exactly_the_cluster_members() -> None:
    for groups in ((("a-1", "b-1"),), (("a-1", "b-1"), ("c-1", "d-1")), (("a-1",), ("b-1",))):
        decisions = ReviewDecisions(
            entailment=(), splits=(SplitDecision(cluster_id="c-a-1", groups=groups),)
        )
        with pytest.raises(ReviewDecisionError, match="c-a-1"):
            run(
                {"a-1": 0, "b-1": 45, "c-1": 90},
                [pair("a-1", "b-1"), pair("b-1", "c-1")],
                decisions,
            )


def test_a_split_decision_for_a_cluster_that_was_not_flagged_is_rejected() -> None:
    decisions = ReviewDecisions(
        entailment=(), splits=(SplitDecision(cluster_id="c-a-1", groups=(("a-1", "b-1"),)),)
    )
    with pytest.raises(ReviewDecisionError, match="c-a-1"):
        run({"a-1": 0, "b-1": 5}, [pair("a-1", "b-1")], decisions)


def test_the_saturation_curve_follows_harvest_order_and_the_configured_step() -> None:
    result, _ = run({"a-1": 0, "b-1": 5, "c-1": 90}, [pair("a-1", "b-1")])
    assert [(p.rulesets_added, p.cluster_count) for p in result.saturation] == [
        (1, 1),
        (2, 1),
        (3, 2),
    ]
    stepped = SETTINGS.model_copy(update={"saturation_step": 2})
    result, _ = run({"a-1": 0, "b-1": 5, "c-1": 90}, [pair("a-1", "b-1")], settings=stepped)
    assert [p.rulesets_added for p in result.saturation] == [2, 3]


def test_statement_texts_are_embedded_once_in_corpus_order() -> None:
    plain = corpus_of(["a-1", "b-1"])
    scoped_first = plain.rulesets[0].model_copy(
        update={"rules": (make_rule("a-1", "a", "text a", scope="Comments"),)}
    )
    corpus = RuleCorpus(rulesets=(scoped_first, plain.rulesets[1]))
    embedder = embedder_for({"a-1": 0, "b-1": 5})
    Canonicalizer(embedder, SETTINGS).canonicalize(corpus, [], NO_DECISIONS)
    assert embedder.calls == [("text a", "text b")]


edge_lists = st.lists(
    st.tuples(st.integers(0, 7), st.integers(0, 7)).filter(lambda e: e[0] < e[1]), max_size=12
)


def components(count: int, edges: list[tuple[int, int]]) -> set[frozenset[int]]:
    reach = {node: {node} for node in range(count)}
    for first, second in edges:
        merged = reach[first] | reach[second]
        for node in merged:
            reach[node] = merged
    return {frozenset(group) for group in reach.values()}


@given(edge_lists, st.data())
def test_clusters_are_the_connected_components_whatever_the_order_of_the_edges(
    edges: list[tuple[int, int]], data: st.DataObject
) -> None:
    names = [f"r{index}-1" for index in range(8)]
    angles = {name: float(index) for index, name in enumerate(names)}
    shuffled = data.draw(st.permutations(edges))
    first, _ = run(angles, [pair(names[a], names[b]) for a, b in edges])
    second, _ = run(angles, [pair(names[a], names[b]) for a, b in shuffled])
    assert first == second
    found = {
        frozenset(int(rule_id[1:-2]) for rule_id in cluster.rule_ids) for cluster in first.clusters
    }
    assert found == components(8, edges)


def test_the_diameter_is_measured_on_the_statements_not_on_scope_and_exceptions() -> None:
    first = make_ruleset("a", [("a-1", "text a")])
    first = first.model_copy(
        update={"rules": (make_rule("a-1", "a", "text a", scope="Comments", exceptions="Quotes"),)}
    )
    second = make_ruleset("b", [("b-1", "text b")], harvest_date=datetime.date(2026, 11, 2))
    corpus = RuleCorpus(rulesets=(first, second))
    embedder = FakeEmbedder(
        {
            "text a": at_angle(0),
            "text a\nScope: Comments\nExceptions: Quotes": at_angle(90),
            "text b": at_angle(0),
        }
    )
    result = Canonicalizer(embedder, SETTINGS).canonicalize(
        corpus, [pair("a-1", "b-1")], NO_DECISIONS
    )
    assert [cluster.resolution for cluster in result.clusters] == [ClusterResolution.AUTO]
