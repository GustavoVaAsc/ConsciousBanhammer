import pytest

from banhammer.core.seeding import Seeder
from banhammer.messages import (
    SelectedServer,
    SelectionSettings,
    ServerRecord,
    ServerSelectionError,
    ServerSelector,
)

MB = 1_000_000


def settings(**overrides: object) -> SelectionSettings:
    values: dict[str, object] = {
        "locales": ("es-ES", "es-419", "en-US", "en-GB"),
        "bytes_per_language": 100 * MB,
        "max_servers_per_language": 100,
        "max_file_bytes": 50 * MB,
    } | overrides
    return SelectionSettings.model_validate(values)


def selector(seed: int = 7, **overrides: object) -> ServerSelector:
    return ServerSelector(settings(**overrides), Seeder(seed))


def servers(locale: str, first: int, count: int) -> list[ServerRecord]:
    return [ServerRecord(id=str(first + index), preferred_locale=locale) for index in range(count)]


def sizes(records: list[ServerRecord], size: int) -> dict[str, int]:
    return {f"{record.id}.json": size for record in records}


def names(chosen: tuple[SelectedServer, ...]) -> list[str]:
    return [server.file_name for server in chosen]


def test_only_servers_of_the_configured_locales_with_a_file_are_candidates() -> None:
    spanish = servers("es-ES", 100, 2)
    english = servers("en-US", 200, 2)
    other = servers("fr", 300, 2) + servers("NA", 400, 2)
    without_file = servers("es-ES", 500, 1)
    file_sizes = sizes(spanish + english + other, 10 * MB)
    chosen = selector().select([*spanish, *english, *other, *without_file], file_sizes)
    assert names(chosen) == ["100.json", "101.json", "200.json", "201.json"]


def test_a_chosen_server_carries_its_locale_and_size() -> None:
    records = servers("es-419", 100, 1) + servers("en-GB", 200, 1)
    file_sizes = {"100.json": 3 * MB, "200.json": 4 * MB}
    assert selector().select(records, file_sizes) == (
        SelectedServer(file_name="100.json", locale="es-419", size_bytes=3 * MB),
        SelectedServer(file_name="200.json", locale="en-GB", size_bytes=4 * MB),
    )


def test_empty_placeholder_files_and_zero_size_files_are_never_chosen() -> None:
    spanish = servers("es-ES", 100, 3)
    english = servers("en-US", 200, 1)
    file_sizes = {
        "empty_100.json": 5 * MB,
        "101.json": 0,
        "102.json": 5 * MB,
        "200.json": 5 * MB,
    }
    chosen = selector().select([*spanish, *english], file_sizes)
    assert names(chosen) == ["102.json", "200.json"]


def test_files_above_the_size_cap_are_skipped() -> None:
    spanish = servers("es-ES", 100, 2)
    english = servers("en-US", 200, 1)
    file_sizes = {"100.json": 50 * MB, "101.json": 50 * MB + 1, "200.json": MB}
    chosen = selector().select([*spanish, *english], file_sizes)
    assert names(chosen) == ["100.json", "200.json"]


def test_the_byte_budget_of_a_language_is_never_exceeded() -> None:
    spanish = servers("es-ES", 100, 30)
    english = servers("en-US", 200, 30)
    file_sizes = sizes(spanish + english, 30 * MB)
    chosen = selector().select([*spanish, *english], file_sizes)
    for prefix in ("1", "2"):
        total = sum(server.size_bytes for server in chosen if server.file_name.startswith(prefix))
        assert 0 < total <= 100 * MB
    assert len(chosen) == 6


def test_the_server_count_of_a_language_is_capped() -> None:
    spanish = servers("es-ES", 100, 20)
    english = servers("en-US", 200, 20)
    file_sizes = sizes(spanish + english, MB)
    chosen = selector(max_servers_per_language=5).select([*spanish, *english], file_sizes)
    assert len(chosen) == 10
    assert len([name for name in names(chosen) if name.startswith("1")]) == 5


def test_locales_of_one_language_share_its_budget_and_count() -> None:
    peninsular = servers("es-ES", 100, 10)
    latin = servers("es-419", 200, 10)
    english = servers("en-US", 300, 1)
    file_sizes = sizes(peninsular + latin + english, MB)
    chosen = selector(max_servers_per_language=4).select(
        [*peninsular, *latin, *english], file_sizes
    )
    spanish_chosen = [server for server in chosen if server.locale.startswith("es")]
    assert len(spanish_chosen) == 4
    assert len(chosen) == 5


def test_a_file_that_does_not_fit_the_remaining_budget_does_not_stop_the_draw() -> None:
    records = servers("es-ES", 100, 3) + servers("en-US", 200, 1)
    file_sizes = {"100.json": 60 * MB, "101.json": 50 * MB, "102.json": 40 * MB, "200.json": MB}
    for seed in range(20):
        chosen = selector(seed).select(records, file_sizes)
        spanish_total = sum(s.size_bytes for s in chosen if s.locale == "es-ES")
        assert 60 * MB <= spanish_total <= 100 * MB


def test_the_same_seed_gives_the_same_selection_whatever_the_input_order() -> None:
    records = servers("es-ES", 100, 40) + servers("en-US", 200, 40)
    file_sizes = {f"{record.id}.json": (int(record.id) % 7 + 1) * 5 * MB for record in records}
    first = selector(3, bytes_per_language=60 * MB).select(records, file_sizes)
    again = selector(3, bytes_per_language=60 * MB).select(records, file_sizes)
    reversed_input = selector(3, bytes_per_language=60 * MB).select(records[::-1], file_sizes)
    assert first == again == reversed_input


def test_different_seeds_draw_different_servers() -> None:
    records = servers("es-ES", 100, 40) + servers("en-US", 200, 40)
    file_sizes = sizes(records, 10 * MB)
    draws = {
        tuple(names(selector(seed, bytes_per_language=50 * MB).select(records, file_sizes)))
        for seed in range(5)
    }
    assert len(draws) > 1


def test_the_draw_is_not_biased_towards_small_or_large_files() -> None:
    records = servers("es-ES", 100, 20) + servers("en-US", 200, 1)
    file_sizes = {f"{record.id}.json": MB if int(record.id) % 2 else 20 * MB for record in records}
    small_count = 0
    runs = 200
    for seed in range(runs):
        chosen = selector(seed, max_servers_per_language=1).select(records, file_sizes)
        small_count += sum(s.size_bytes == MB for s in chosen if s.locale == "es-ES")
    assert 0.3 < small_count / runs < 0.7


def test_a_language_without_a_candidate_is_an_error_naming_it() -> None:
    records = servers("es-ES", 100, 2) + servers("en-US", 200, 2)
    file_sizes = sizes(servers("es-ES", 100, 2), MB)
    with pytest.raises(ServerSelectionError, match="en"):
        selector().select(records, file_sizes)


def test_a_server_listed_twice_counts_once() -> None:
    records = servers("es-ES", 100, 1) * 2 + servers("en-US", 200, 1)
    chosen = selector().select(records, {"100.json": MB, "200.json": MB})
    assert names(chosen) == ["100.json", "200.json"]


def test_a_selector_gives_the_same_selection_every_time_it_is_asked() -> None:
    records = servers("es-ES", 100, 30) + servers("en-US", 200, 30)
    file_sizes = sizes(records, 10 * MB)
    one = selector(1, bytes_per_language=50 * MB)
    assert one.select(records, file_sizes) == one.select(records, file_sizes)


def test_the_candidates_of_one_language_never_change_the_draw_of_another() -> None:
    spanish = servers("es-ES", 100, 40)
    english = servers("en-US", 200, 40)
    more_english = servers("en-US", 300, 25)
    file_sizes = sizes(spanish + english + more_english, 10 * MB)
    few = selector(5, bytes_per_language=50 * MB).select(spanish + english, file_sizes)
    many = selector(5, bytes_per_language=50 * MB).select(
        spanish + english[:10] + more_english, file_sizes
    )
    assert [s for s in few if s.locale == "es-ES"] == [s for s in many if s.locale == "es-ES"]
    assert [s for s in few if s.locale == "en-US"] != [s for s in many if s.locale == "en-US"]


def test_an_id_listed_twice_with_different_locales_is_an_error_whatever_the_order() -> None:
    first = ServerRecord(id="100", preferred_locale="es-ES")
    second = ServerRecord(id="100", preferred_locale="en-US")
    english = servers("en-US", 200, 1)
    file_sizes = {"100.json": MB, "200.json": MB}
    for records in ([first, second, *english], [second, first, *english]):
        with pytest.raises(ServerSelectionError, match=r"1 server id\(s\)") as raised:
            selector().select(records, file_sizes)
        assert "100" not in str(raised.value)


def test_a_selector_seeded_from_the_core_seed_repeats_its_draw() -> None:
    records = servers("es-ES", 100, 30) + servers("en-US", 200, 30)
    file_sizes = sizes(records, 10 * MB)
    chosen = [
        ServerSelector.seeded(settings(bytes_per_language=50 * MB), seed).select(
            records, file_sizes
        )
        for seed in (4, 4, 5)
    ]
    assert chosen[0] == chosen[1]
    assert chosen[0] != chosen[2]
