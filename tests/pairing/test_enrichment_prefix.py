import polars as pl
import pytest

from banhammer.pairing import FrozenPrefix, TableHash

NAMES = ("messages", "message_partitions", "ruleset_partitions", "pairs")


def frozen_tables() -> dict[str, pl.DataFrame]:
    return {
        name: pl.DataFrame({"id": [f"{name}-{index}" for index in range(4)], "n": [1, 2, 3, 4]})
        for name in NAMES
    }


def enriched_from(frozen: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    new = pl.DataFrame({"id": ["new"], "n": [9]})
    return {name: pl.concat([table, new]) for name, table in frozen.items()}


def test_appended_rows_leave_the_frozen_prefix_intact() -> None:
    frozen = frozen_tables()
    prefix = FrozenPrefix.of(frozen)
    assert prefix.violations(enriched_from(frozen)) == ()


@pytest.mark.parametrize("name", NAMES)
def test_a_changed_frozen_row_is_reported_for_its_table_only(name: str) -> None:
    frozen = frozen_tables()
    enriched = enriched_from(frozen)
    enriched[name] = enriched[name].with_columns(
        pl.when(pl.col("id") == f"{name}-2").then(99).otherwise(pl.col("n")).alias("n")
    )
    violations = FrozenPrefix.of(frozen).violations(enriched)
    assert len(violations) == 1
    assert violations[0].startswith(f"{name}: ")


@pytest.mark.parametrize("name", NAMES)
def test_a_reordered_frozen_row_is_reported(name: str) -> None:
    frozen = frozen_tables()
    enriched = enriched_from(frozen)
    enriched[name] = enriched[name].sort("id", descending=True)
    assert len(FrozenPrefix.of(frozen).violations(enriched)) == 1


def test_a_table_shorter_than_its_frozen_start_is_reported() -> None:
    frozen = frozen_tables()
    enriched = enriched_from(frozen)
    enriched["pairs"] = enriched["pairs"].head(2)
    assert FrozenPrefix.of(frozen).violations(enriched) == (
        "pairs: the first 4 rows are not the frozen rows",
    )


def test_a_table_hash_records_the_row_count_and_a_stable_digest() -> None:
    table = frozen_tables()["pairs"]
    assert TableHash.of(table) == TableHash.of(table.clone())
    assert TableHash.of(table).rows == 4
