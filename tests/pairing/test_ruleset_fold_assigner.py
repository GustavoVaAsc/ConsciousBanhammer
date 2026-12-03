from collections import Counter

import numpy as np
import polars as pl
import pytest
import yaml

from banhammer.pairing import RulesetFoldAssigner, RulesetInfo
from banhammer.pairing.errors import PartitionError
from pairing_frames import REPO_ROOT, build_settings, ruleset_info

SEEDS = range(10)


def assigner(seed: int = 0, folds: int = 3) -> RulesetFoldAssigner:
    return RulesetFoldAssigner(build_settings(outer_folds=folds), np.random.default_rng(seed))


def corpus() -> list[RulesetInfo]:
    return [
        ruleset_info("en-1"),
        ruleset_info("en-2"),
        ruleset_info("en-3", platform="reddit"),
        ruleset_info("en-4", platform="reddit"),
        ruleset_info("en-5", platform="reddit"),
        ruleset_info("en-6", platform="reddit"),
        ruleset_info("es-1", language="es", platform="mastodon"),
        ruleset_info("es-2", language="es", platform="mastodon"),
        ruleset_info("es-3", language="es", platform="forum"),
        ruleset_info("es-4", language="es", platform="reddit"),
    ]


def repository_rulesets() -> list[RulesetInfo]:
    headers = [
        yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted((REPO_ROOT / "rulesets").glob("*.yaml"))
    ]
    return [
        ruleset_info(header["ruleset_id"], language=header["language"], platform=header["platform"])
        for header in headers
    ]


def languages_per_fold(rulesets: list[RulesetInfo], folds: dict[str, int]) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for ruleset in rulesets:
        grouped.setdefault(folds[ruleset.ruleset_id], []).append(ruleset.language)
    return grouped


def stratum_spreads(rulesets: list[RulesetInfo], folds: dict[str, int], n_folds: int) -> list[int]:
    strata: dict[tuple[str, str], Counter[int]] = {}
    for ruleset in rulesets:
        strata.setdefault(ruleset.stratum, Counter())[folds[ruleset.ruleset_id]] += 1
    spreads = []
    for counts in strata.values():
        tally = [counts[fold] for fold in range(1, n_folds + 1)]
        spreads.append(max(tally) - min(tally))
    return spreads


def test_every_ruleset_is_held_out_in_exactly_one_known_fold() -> None:
    folds = assigner().assign(corpus())
    assert set(folds) == {ruleset.ruleset_id for ruleset in corpus()}
    assert set(folds.values()) == {1, 2, 3}


@pytest.mark.parametrize("seed", SEEDS)
def test_every_fold_holds_both_languages(seed: int) -> None:
    folds = assigner(seed).assign(corpus())
    for members in languages_per_fold(corpus(), folds).values():
        assert set(members) == {"en", "es"}


@pytest.mark.parametrize("seed", SEEDS)
def test_each_language_and_platform_stratum_spreads_by_at_most_one(seed: int) -> None:
    folds = assigner(seed).assign(corpus())
    assert max(stratum_spreads(corpus(), folds, 3)) <= 1


@pytest.mark.parametrize("seed", SEEDS)
def test_the_folds_differ_in_size_by_at_most_one_ruleset(seed: int) -> None:
    sizes = Counter(assigner(seed).assign(corpus()).values())
    assert max(sizes.values()) - min(sizes.values()) <= 1


def test_the_same_seed_gives_the_same_assignment_whatever_the_input_order() -> None:
    forward = assigner(3).assign(corpus())
    backward = assigner(3).assign(list(reversed(corpus())))
    assert forward == backward


def test_other_seeds_deal_the_rulesets_differently() -> None:
    assert len({tuple(sorted(assigner(seed).assign(corpus()).items())) for seed in SEEDS}) > 1


def test_a_language_with_fewer_rulesets_than_folds_is_an_error() -> None:
    with pytest.raises(PartitionError, match="es"):
        assigner(folds=5).assign([*corpus(), ruleset_info("en-7")])


def test_a_corpus_without_one_of_the_languages_is_an_error() -> None:
    english = [ruleset for ruleset in corpus() if ruleset.language == "en"]
    with pytest.raises(PartitionError, match="es"):
        assigner().assign(english)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_28_curated_rulesets_fill_five_folds_with_both_languages_and_a_balanced_share(
    seed: int,
) -> None:
    rulesets = repository_rulesets()
    folds = assigner(seed, folds=5).assign(rulesets)
    assert len(rulesets) == 28
    sizes = Counter(folds.values())
    assert set(sizes) == {1, 2, 3, 4, 5}
    assert max(sizes.values()) - min(sizes.values()) <= 1
    spanish_share = sum(ruleset.language == "es" for ruleset in rulesets) / len(rulesets)
    for members in languages_per_fold(rulesets, folds).values():
        assert set(members) == {"en", "es"}
        assert abs(members.count("es") / len(members) - spanish_share) <= 0.15


@pytest.mark.parametrize("seed", SEEDS)
def test_the_curated_strata_spread_by_at_most_one_over_five_folds(seed: int) -> None:
    rulesets = repository_rulesets()
    folds = assigner(seed, folds=5).assign(rulesets)
    assert max(stratum_spreads(rulesets, folds, 5)) <= 1


def test_collect_joins_the_language_and_platform_of_each_ruleset() -> None:
    rulesets = pl.DataFrame(
        {
            "ruleset_id": ["b", "a"],
            "platform": ["reddit", "discord"],
            "language": ["es", "en"],
            "rule_count": [1, 2],
        }
    )
    assert RulesetInfo.collect(rulesets) == (
        RulesetInfo(ruleset_id="a", language="en", platform="discord"),
        RulesetInfo(ruleset_id="b", language="es", platform="reddit"),
    )
