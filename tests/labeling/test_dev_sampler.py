import polars as pl

from banhammer.labeling import DevSampler, DevSource, DevStratum

HIT_RULES = pl.List(pl.Struct({"rule_id": pl.String, "p_yes": pl.Float64}))


def labels(count: int, hit_every: int = 3, unanswered: int = 0) -> pl.DataFrame:
    rows = []
    for n in range(count):
        answered = n >= unanswered
        hits = [{"rule_id": "r-01", "p_yes": 0.9}] if n % hit_every == 0 else []
        rows.append(
            {
                "pair_id": f"alpha|m{n:03d}",
                "verdict": ("V1" if hits else "V0") if answered else None,
                "hit_rules": hits if answered else None,
            }
        )
    return pl.DataFrame(
        rows, schema={"pair_id": pl.String, "verdict": pl.String, "hit_rules": HIT_RULES}
    )


def sampler(size: int = 20, seed: int = 4) -> DevSampler:
    return DevSampler(size, seed)


def test_half_the_pairs_are_uniform_and_half_have_a_hit() -> None:
    draw = sampler().draw(labels(200))
    assert len(draw.pair_ids) == 20 == len(set(draw.pair_ids))
    assert sum(source is DevSource.UNIFORM for source in draw.sources.values()) == 10
    assert sum(source is DevSource.HIT for source in draw.sources.values()) == 10
    hit_ids = {f"alpha|m{n:03d}" for n in range(0, 200, 3)}
    hit_half = {pair for pair, source in draw.sources.items() if source is DevSource.HIT}
    assert hit_half <= hit_ids
    assert draw.report.uniform == draw.report.hit == 10
    assert not draw.report.hit_short


def test_the_draw_is_seeded_and_does_not_depend_on_the_row_order() -> None:
    frame = labels(200)
    assert sampler().draw(frame).pair_ids == sampler().draw(frame).pair_ids
    assert sampler().draw(frame.reverse()).pair_ids == sampler().draw(frame).pair_ids
    assert sampler(seed=5).draw(frame).pair_ids != sampler().draw(frame).pair_ids


def test_the_order_does_not_give_the_half_away() -> None:
    draw = sampler().draw(labels(200))
    order = [draw.sources[pair] for pair in draw.pair_ids]
    assert order != sorted(order, key=lambda source: source.value)


def test_an_odd_size_gives_the_extra_pair_to_the_hit_half() -> None:
    draw = sampler(size=21).draw(labels(200))
    assert (draw.report.uniform, draw.report.hit) == (10, 11)


def test_a_pair_that_is_both_uniform_and_a_hit_is_drawn_once() -> None:
    draw = sampler(size=20).draw(labels(24, hit_every=1))
    assert len(set(draw.pair_ids)) == len(draw.pair_ids) == 20


def test_too_few_pairs_with_a_hit_leave_the_hit_half_short_and_say_so() -> None:
    draw = sampler().draw(labels(200, hit_every=50))
    assert draw.report.hit_short
    assert draw.report.uniform == 10
    assert draw.report.hit < 10
    assert draw.report.pairs_with_hit == 4


def test_a_pool_smaller_than_the_size_gives_what_there_is() -> None:
    draw = sampler(size=100).draw(labels(12))
    assert len(draw.pair_ids) == len(set(draw.pair_ids)) <= 12
    assert draw.report.labelled_pairs == 12


def test_a_run_that_labelled_only_a_subset_draws_from_the_answered_pairs() -> None:
    draw = sampler().draw(labels(60, unanswered=30))
    assert all(pair_id >= "alpha|m030" for pair_id in draw.pair_ids)
    assert draw.report.labelled_pairs == 30
    assert draw.report.unanswered_excluded == 30


def test_nothing_answered_gives_an_empty_draw() -> None:
    draw = sampler().draw(labels(10, unanswered=10))
    assert draw.pair_ids == []
    assert draw.report.hit_short


def frozen_of(draw_ids: list[str], sources: dict[str, DevSource]) -> list[DevStratum]:
    return [DevStratum(pair_id=pair_id, source=sources[pair_id]) for pair_id in draw_ids]


def test_a_frozen_draw_is_kept_whole_when_the_pool_grows() -> None:
    first = sampler().draw(labels(60))
    frozen = frozen_of(first.pair_ids, first.sources)
    again = sampler().draw(labels(400), frozen)
    assert again.pair_ids == first.pair_ids
    assert again.sources == first.sources
    assert (again.report.kept, again.report.added) == (20, 0)


def test_a_frozen_draw_is_kept_when_the_hit_set_changes() -> None:
    first = sampler().draw(labels(200, hit_every=3))
    frozen = frozen_of(first.pair_ids, first.sources)
    changed = sampler().draw(labels(200, hit_every=7), frozen)
    assert changed.pair_ids == first.pair_ids
    assert changed.sources == first.sources


def test_a_larger_size_adds_to_the_frozen_draw_and_never_replaces_it() -> None:
    first = sampler(size=20).draw(labels(200))
    frozen = frozen_of(first.pair_ids, first.sources)
    bigger = sampler(size=30).draw(labels(200), frozen)
    assert bigger.pair_ids[:20] == first.pair_ids
    assert len(bigger.pair_ids) == len(set(bigger.pair_ids)) == 30
    assert (bigger.report.uniform, bigger.report.hit) == (15, 15)
    assert (bigger.report.kept, bigger.report.added) == (20, 10)


def test_a_draw_that_fell_short_is_completed_when_more_pairs_with_a_hit_exist() -> None:
    first = sampler().draw(labels(200, hit_every=50))
    assert first.report.hit_short
    frozen = frozen_of(first.pair_ids, first.sources)
    later = sampler().draw(labels(200, hit_every=3), frozen)
    assert later.pair_ids[: len(first.pair_ids)] == first.pair_ids
    assert not later.report.hit_short
    assert len(later.pair_ids) == 20


def test_frozen_pairs_that_are_no_longer_answered_are_still_kept() -> None:
    first = sampler().draw(labels(60))
    frozen = frozen_of(first.pair_ids, first.sources)
    later = sampler().draw(labels(60, unanswered=60), frozen)
    assert later.pair_ids == first.pair_ids
