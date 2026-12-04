import polars as pl
import pytest

from banhammer.messages import validate_frame
from banhammer.pairing import (
    EnrichmentBuild,
    EnrichmentExclusions,
    FrozenPool,
    Invariant,
    MessageExclusions,
    MessageSourcesSchema,
    PairingArtifacts,
    PairSamplingSchema,
    SplitInvariantChecker,
)
from enrichment_scenario import POOL_FRACTION, combined_settings, enrich
from pairing_scenario import rulesets_frame

Result = tuple[FrozenPool, EnrichmentBuild]


@pytest.fixture(scope="module")
def result() -> Result:
    return enrich()


def test_the_frozen_rows_come_first_and_are_identical(result: Result) -> None:
    frozen, build = result
    assert build.pairs.head(frozen.pairs.height).equals(frozen.pairs)
    assert build.message_partitions.head(frozen.message_partitions.height).equals(
        frozen.message_partitions
    )
    assert build.messages.head(frozen.messages.height).equals(frozen.messages)
    assert build.ruleset_partitions.equals(frozen.ruleset_partitions)


def test_the_frozen_pair_ids_folds_and_roles_are_unchanged(result: Result) -> None:
    frozen, build = result
    columns = ["pair_id", "fold", "role"]
    before = frozen.pairs.select(columns).sort(columns)
    after = build.pairs.filter(pl.col("pair_id").is_in(frozen.pairs["pair_id"].implode())).select(
        columns
    )
    assert after.sort(columns).equals(before)
    assert build.pairs.filter(
        pl.col("pair_id").is_in(frozen.pairs["pair_id"].implode())
    ).height == (frozen.pairs.height)


def test_the_new_pairs_are_added_for_every_source(result: Result) -> None:
    frozen, build = result
    new = build.pairs.filter(~pl.col("pair_id").is_in(frozen.pairs["pair_id"].implode()))
    expected = {"random", "mined", "civil_comments", "toxicity_protests_es", "clandestino_ai"}
    assert expected <= set(build.pair_sampling["source"])
    assert new.height > 0


def test_pair_sampling_has_one_valid_row_for_every_pair(result: Result) -> None:
    _, build = result
    validate_frame(PairSamplingSchema, build.pair_sampling)
    assert build.pair_sampling.columns == ["pair_id", "source", "inclusion_probability"]
    assert build.pair_sampling.height == build.pairs["pair_id"].n_unique()
    assert set(build.pair_sampling["pair_id"]) == set(build.pairs["pair_id"])
    validate_frame(MessageSourcesSchema, build.message_sources)


def test_a_frozen_pair_has_the_source_random_and_a_probability_in_the_unit_interval(
    result: Result,
) -> None:
    frozen, build = result
    random = build.pair_sampling.filter(pl.col("source") == "random")
    assert set(random["pair_id"]) == set(frozen.pairs["pair_id"])
    assert random["inclusion_probability"].min() > 0
    assert random["inclusion_probability"].max() <= 1


def test_an_unmined_frozen_pair_has_the_probability_of_the_random_draw_alone(
    result: Result,
) -> None:
    frozen, build = result
    plan = frozen.manifest.settings
    ruleset_fold = dict(frozen.ruleset_partitions.select("ruleset_id", "fold").iter_rows())
    cell = (
        frozen.message_partitions.filter(pl.col("fold").is_not_null())
        .group_by("language", "fold")
        .agg(pl.col("dup_group_id").n_unique().alias("groups"))
    )
    groups = {(language, fold): n for language, fold, n in cell.iter_rows()}
    tested = frozen.pairs.filter(
        (pl.col("role") == "test") & (pl.col("message_id") != frozen.draws["message_id"][0])
    )
    inclusion = dict(build.pair_sampling.select("pair_id", "inclusion_probability").iter_rows())
    for pair_id, ruleset_id, language, fold in tested.select(
        "pair_id", "ruleset_id", "language", "fold"
    ).iter_rows():
        quota = plan.quota(ruleset_fold[ruleset_id], fold)
        expected = POOL_FRACTION * quota / groups[(language, fold)]
        assert inclusion[pair_id] == pytest.approx(expected)


def test_a_mined_frozen_message_is_also_reachable_through_the_enriched_draw(
    result: Result,
) -> None:
    frozen, build = result
    pair_ids = frozen.pairs.filter(pl.col("message_id") == frozen.draws["message_id"][0])["pair_id"]
    mined = build.pair_sampling.filter(pl.col("pair_id").is_in(pair_ids.implode()))
    plain = build.pair_sampling.filter(
        pl.col("source") == "random", ~pl.col("pair_id").is_in(pair_ids.implode())
    )
    assert mined.height > 0
    assert plain.height > 0
    assert mined["inclusion_probability"].min() > plain["inclusion_probability"].min()


def test_training_only_pairs_have_no_test_row_and_no_fold_for_their_message(
    result: Result,
) -> None:
    _, build = result
    training = build.pairs.filter(pl.col("message_id").str.starts_with("external:ai-"))
    assert training.height > 0
    assert set(training["role"]) == {"train"}
    left_out = build.message_partitions.filter(pl.col("message_id").str.starts_with("external:ai-"))
    assert set(left_out["left_out_reason"]) == {"training_only"}
    assert left_out["fold"].is_null().all()


def test_a_new_message_of_a_known_channel_takes_the_fold_of_that_channel(result: Result) -> None:
    frozen, build = result
    folds = dict(frozen.message_partitions.select("channel_id", "fold").unique().iter_rows())
    extras = build.message_partitions.filter(pl.col("message_id").str.starts_with("discord:extra-"))
    assert extras.height > 0
    for channel, fold in extras.select("channel_id", "fold").iter_rows():
        assert fold == folds[channel]


def test_new_channels_are_never_split_over_folds(result: Result) -> None:
    _, build = result
    per_channel = (
        build.message_partitions.filter(pl.col("fold").is_not_null())
        .group_by("channel_id")
        .agg(pl.col("fold").n_unique())
    )
    assert per_channel["fold"].max() == 1


def test_the_new_share_of_the_tested_pairs_is_near_the_target(result: Result) -> None:
    _, build = result
    assert build.manifest.counts.new_pair_share == pytest.approx(0.35, abs=0.05)


def test_the_enriched_pairs_satisfy_every_split_invariant(result: Result) -> None:
    frozen, build = result
    flags = MessageExclusions(frozenset(frozen.messages["message_id"]), frozenset())
    mined = build.message_sources.filter(pl.col("source") == "mined")["message_id"]
    mined_flags = MessageExclusions(frozenset(mined), frozenset())
    artifacts = PairingArtifacts(
        pairs=build.pairs,
        ruleset_partitions=build.ruleset_partitions,
        message_partitions=build.message_partitions,
        messages=build.messages.select("message_id", "channel_id", "dup_group_id", "language"),
        rulesets=rulesets_frame(),
        manifest=build.pairing_manifest,
        exclusions=EnrichmentExclusions(flags, mined_flags).for_pool(build.message_sources),
    )
    checker = SplitInvariantChecker(artifacts, combined_settings(frozen.manifest.settings))
    assert {invariant: checker.violations(invariant) for invariant in Invariant} == dict.fromkeys(
        Invariant, ()
    )
