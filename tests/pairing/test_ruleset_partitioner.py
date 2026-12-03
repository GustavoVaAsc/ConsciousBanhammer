from collections import Counter

import numpy as np
import polars as pl
import pytest

from banhammer.pairing import RulesetInfo, RulesetPartitioner, partition_names
from banhammer.pairing.errors import PartitionError
from pairing_frames import build_settings, ruleset_info


def partitioner(seed: int = 0, **overrides: object) -> RulesetPartitioner:
    return RulesetPartitioner(build_settings(**overrides), np.random.default_rng(seed))


def spread(
    corpus: list[RulesetInfo], partitions: dict[str, str]
) -> dict[tuple[str, str], list[int]]:
    folds = sorted({name for name in partitions.values() if name != "test"})
    counts: dict[tuple[str, str], Counter[str]] = {}
    for ruleset in corpus:
        stratum = (ruleset.language, ruleset.platform)
        counts.setdefault(stratum, Counter())
        if partitions[ruleset.ruleset_id] != "test":
            counts[stratum][partitions[ruleset.ruleset_id]] += 1
    return {stratum: [tally[fold] for fold in folds] for stratum, tally in counts.items()}


def corpus() -> list[RulesetInfo]:
    return [
        ruleset_info("en-1", clusters=("c1", "c2")),
        ruleset_info("en-2", clusters=("c1", "c3")),
        ruleset_info("en-3", clusters=("c1", "c4"), platform="reddit"),
        ruleset_info("en-4", clusters=("c1", "c5"), platform="reddit"),
        ruleset_info("es-1", language="es", platform="mastodon", clusters=("c1", "c6")),
        ruleset_info("es-2", language="es", platform="mastodon", clusters=("c1", "c7")),
        ruleset_info("es-3", language="es", platform="forum", clusters=("c1", "c8")),
    ]


def test_partition_names_are_test_then_the_folds() -> None:
    assert partition_names(3) == ("test", "fold_1", "fold_2", "fold_3")


@pytest.mark.parametrize("seed", range(6))
def test_the_configured_number_of_rulesets_of_each_language_is_held_out(seed: int) -> None:
    assignment = partitioner(seed).assign(corpus())
    held_out = {name for name, part in assignment.partitions.items() if part == "test"}
    assert len([name for name in held_out if name.startswith("en-")]) == 1
    assert len([name for name in held_out if name.startswith("es-")]) == 1


@pytest.mark.parametrize("seed", range(8))
def test_held_out_rulesets_cover_the_platforms_before_repeating_one(seed: int) -> None:
    assignment = partitioner(seed, holdout={"en": 2, "es": 2}).assign(corpus())
    platforms = {
        ruleset.platform
        for ruleset in corpus()
        if assignment.partitions[ruleset.ruleset_id] == "test" and ruleset.language == "en"
    }
    assert platforms == {"discord", "reddit"}


@pytest.mark.parametrize("seed", range(6))
def test_every_fold_gets_a_ruleset_and_each_stratum_spreads_by_at_most_one(seed: int) -> None:
    assignment = partitioner(seed, n_folds=2).assign(corpus())
    folds = Counter(part for part in assignment.partitions.values() if part != "test")
    assert set(folds) == {"fold_1", "fold_2"}
    for counts in spread(corpus(), assignment.partitions).values():
        assert max(counts) - min(counts) <= 1


def test_the_same_seed_gives_the_same_assignment() -> None:
    first = partitioner(3).assign(corpus())
    second = partitioner(3).assign(corpus())
    assert first == second


def test_every_ruleset_gets_exactly_one_known_partition() -> None:
    assignment = partitioner().assign(corpus())
    assert set(assignment.partitions) == {ruleset.ruleset_id for ruleset in corpus()}
    assert set(assignment.partitions.values()) <= set(partition_names(2))


def test_fewer_training_rulesets_than_folds_is_an_error() -> None:
    with pytest.raises(PartitionError, match="folds"):
        partitioner(n_folds=6).assign(corpus())


def test_holding_out_every_ruleset_of_a_language_is_an_error() -> None:
    with pytest.raises(PartitionError, match="es"):
        partitioner(holdout={"en": 1, "es": 3}).assign(corpus())


@pytest.mark.parametrize("seed", range(6))
def test_pinned_rulesets_are_exactly_the_held_out_ones_whatever_the_seed(seed: int) -> None:
    assignment = partitioner(seed, holdout_pinned=["en-4", "es-3"]).assign(corpus())
    held_out = {name for name, part in assignment.partitions.items() if part == "test"}
    assert held_out == {"en-4", "es-3"}


def test_an_empty_pin_list_keeps_the_random_draw() -> None:
    assert partitioner(3, holdout_pinned=[]).assign(corpus()) == partitioner(3).assign(corpus())
    drawn = {
        next(
            name
            for name, part in partitioner(seed).assign(corpus()).partitions.items()
            if part == "test" and name.startswith("en-")
        )
        for seed in range(12)
    }
    assert len(drawn) > 1


def test_a_pinned_ruleset_that_does_not_exist_is_an_error() -> None:
    with pytest.raises(PartitionError, match="en-9"):
        partitioner(holdout_pinned=["en-1", "es-3", "en-9"]).assign(corpus())


@pytest.mark.parametrize(
    ("pinned", "language"),
    [
        (["en-1", "en-2", "es-3"], "en"),
        (["es-3"], "en"),
        (["en-1"], "es"),
        (["en-1", "es-1", "es-2"], "es"),
    ],
)
def test_pinned_rulesets_that_do_not_match_the_holdout_count_are_an_error(
    pinned: list[str], language: str
) -> None:
    with pytest.raises(PartitionError, match=rf"pinned {language} ruleset"):
        partitioner(holdout_pinned=pinned).assign(corpus())


def test_pinning_every_ruleset_of_a_language_leaves_no_training_and_is_an_error() -> None:
    with pytest.raises(PartitionError, match="es"):
        partitioner(
            holdout={"en": 1, "es": 3}, holdout_pinned=["en-1", "es-1", "es-2", "es-3"]
        ).assign(corpus())


def test_a_pinned_ruleset_without_a_new_cluster_is_kept_and_reported_not_swapped() -> None:
    assignment = partitioner(n_folds=2, holdout_pinned=["a", "es-1"]).assign(repairable())
    assert assignment.partitions["a"] == "test"
    assert assignment.swaps == 0
    assert assignment.without_new_cluster == ("a",)


def repairable() -> list[RulesetInfo]:
    return [
        ruleset_info("a", clusters=("c1",)),
        ruleset_info("b", clusters=("c1",)),
        ruleset_info("c", clusters=("c2",)),
        ruleset_info("es-1", language="es", platform="mastodon", clusters=("c3",)),
        ruleset_info("es-2", language="es", platform="mastodon", clusters=("c4",)),
    ]


@pytest.mark.parametrize("seed", range(8))
def test_a_held_out_ruleset_without_a_new_cluster_is_swapped_for_one_that_has_it(
    seed: int,
) -> None:
    assignment = partitioner(seed, n_folds=2).assign(repairable())
    assert assignment.partitions["c"] == "test"
    assert assignment.without_new_cluster == ()


@pytest.mark.parametrize("seed", range(8))
def test_without_repair_tries_the_unrepaired_rulesets_are_reported(seed: int) -> None:
    assignment = partitioner(seed, n_folds=2, repair_max_tries=0).assign(repairable())
    held_out_en = next(
        name for name, part in assignment.partitions.items() if part == "test" and len(name) == 1
    )
    assert assignment.swaps == 0
    assert assignment.without_new_cluster == (() if held_out_en == "c" else (held_out_en,))


def test_a_ruleset_that_cannot_be_repaired_is_reported_not_raised() -> None:
    same = [
        ruleset_info("a", clusters=("c1",)),
        ruleset_info("b", clusters=("c1",)),
        ruleset_info("c", clusters=("c1",)),
        ruleset_info("es-1", language="es", platform="mastodon", clusters=("c3",)),
        ruleset_info("es-2", language="es", platform="mastodon", clusters=("c4",)),
    ]
    assignment = partitioner(n_folds=2).assign(same)
    held_out_en = next(
        name for name, part in assignment.partitions.items() if part == "test" and len(name) == 1
    )
    assert held_out_en in assignment.without_new_cluster
    assert assignment.swaps <= 5


def test_collect_joins_the_cluster_ids_of_each_ruleset() -> None:
    rulesets = pl.DataFrame(
        {
            "ruleset_id": ["a", "b"],
            "platform": ["discord", "reddit"],
            "language": ["en", "es"],
            "rule_count": [2, 1],
        }
    )
    clusters = pl.DataFrame({"ruleset_id": ["a", "a", "b"], "cluster_id": ["c-1", "c-2", "c-1"]})
    assert set(RulesetInfo.collect(rulesets, clusters)) == {
        RulesetInfo(
            ruleset_id="a",
            language="en",
            platform="discord",
            rule_count=2,
            cluster_ids=frozenset({"c-1", "c-2"}),
        ),
        RulesetInfo(
            ruleset_id="b",
            language="es",
            platform="reddit",
            rule_count=1,
            cluster_ids=frozenset({"c-1"}),
        ),
    }


@pytest.mark.parametrize("seed", range(10))
def test_repair_prefers_a_partner_that_has_a_new_cluster_itself(seed: int) -> None:
    twins = [
        ruleset_info("a", clusters=("c1",)),
        ruleset_info("b", clusters=("c1",)),
        ruleset_info("c", clusters=("c2",)),
        ruleset_info("es-1", language="es", platform="mastodon", clusters=("c3",)),
        ruleset_info("es-2", language="es", platform="mastodon", clusters=("c4",)),
    ]
    assignment = partitioner(seed, n_folds=2, repair_max_tries=1).assign(twins)
    assert assignment.partitions["c"] == "test"
    assert assignment.without_new_cluster == ()


@pytest.mark.parametrize("seed", range(10))
def test_two_held_out_rulesets_without_new_clusters_are_both_repaired(seed: int) -> None:
    rulesets = [
        ruleset_info("a", clusters=("c1",)),
        ruleset_info("b", clusters=("c1",)),
        ruleset_info("c", clusters=("c2",)),
        ruleset_info("d", clusters=("c3",)),
        ruleset_info("e", clusters=("c4",)),
        ruleset_info("es-1", language="es", platform="mastodon", clusters=("c5",)),
        ruleset_info("es-2", language="es", platform="mastodon", clusters=("c6",)),
    ]
    assignment = partitioner(
        seed, n_folds=2, holdout={"en": 2, "es": 1}, repair_max_tries=4
    ).assign(rulesets)
    assert assignment.without_new_cluster == ()
