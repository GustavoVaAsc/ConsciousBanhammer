import json
import logging
from pathlib import Path

import pytest

from banhammer.messages import (
    HurtlexLevel,
    LexiconLoader,
    LexiconSettings,
    PinnedFile,
    ScamDomainLoader,
    ScamSettings,
    SeedIdReader,
)
from banhammer.messages.checksum import require_checksum, sha256_of
from banhammer.messages.errors import MiningError
from banhammer.messages.text_cleaning import fold_text, guard_skeleton


def pinned(path: Path) -> PinnedFile:
    return PinnedFile(path=path, sha256=sha256_of(path))


def hurtlex(path: Path, rows: list[tuple[str, str]]) -> PinnedFile:
    lines = ["id\tpos\tcategory\tstereotype\tlemma\tlevel"]
    lines += [f"x\tn\tcds\t\t{lemma}\t{level}" for lemma, level in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pinned(path)


def lexicon_settings(tmp_path: Path, regional: str, levels: list[HurtlexLevel]) -> LexiconSettings:
    regional_file = tmp_path / "regional.txt"
    regional_file.write_text(regional, encoding="utf-8")
    return LexiconSettings(
        hurtlex_es=hurtlex(
            tmp_path / "es.tsv", [("Idiota", "conservative"), ("tonto", "inclusive")]
        ),
        hurtlex_en=hurtlex(
            tmp_path / "en.tsv", [("fool", "inclusive"), ("two words", "conservative")]
        ),
        hurtlex_levels=tuple(levels),
        regional_file=regional_file,
    )


def test_the_conservative_level_leaves_the_inclusive_lemmas_out(tmp_path: Path) -> None:
    settings = lexicon_settings(tmp_path, "pendejo\n", [HurtlexLevel.CONSERVATIVE])
    assert LexiconLoader(settings).load() == {"idiota", "pendejo"}


def test_both_levels_add_the_inclusive_lemmas_and_multiword_terms_are_skipped(
    tmp_path: Path,
) -> None:
    settings = lexicon_settings(tmp_path, "", [HurtlexLevel.CONSERVATIVE, HurtlexLevel.INCLUSIVE])
    assert LexiconLoader(settings).load() == {"idiota", "tonto", "fool"}


def test_a_regional_line_that_is_not_one_short_word_is_named_by_number_only(
    tmp_path: Path,
) -> None:
    settings = lexicon_settings(
        tmp_path, "bien\nsecret phrase here\n" + "x" * 41 + "\n", [HurtlexLevel.CONSERVATIVE]
    )
    with pytest.raises(MiningError, match=r"\[2, 3\]") as error:
        LexiconLoader(settings).load()
    assert "secret" not in str(error.value)


def test_a_hurtlex_lemma_with_quotes_is_read_as_plain_text(tmp_path: Path) -> None:
    settings = lexicon_settings(tmp_path, "", [HurtlexLevel.CONSERVATIVE])
    quoted = settings.model_copy(
        update={
            "hurtlex_en": hurtlex(
                tmp_path / "quoted.tsv", [('"c" word', "conservative"), ("idiot", "conservative")]
            )
        }
    )
    assert LexiconLoader(quoted).load() == {"idiota", "idiot"}


def test_an_unreadable_hurtlex_file_does_not_chain_the_polars_error(tmp_path: Path) -> None:
    path = tmp_path / "ragged.tsv"
    path.write_text("id\tlemma\tlevel\nx\tsecretterm\tconservative\textra\n", encoding="utf-8")
    settings = lexicon_settings(tmp_path, "", [HurtlexLevel.CONSERVATIVE])
    broken = settings.model_copy(update={"hurtlex_es": pinned(path)})
    with pytest.raises(MiningError) as error:
        LexiconLoader(broken).load()
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


def test_a_hurtlex_file_without_the_level_column_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.tsv"
    path.write_text("id\tlemma\nx\tidiota\n", encoding="utf-8")
    settings = lexicon_settings(tmp_path, "", [HurtlexLevel.CONSERVATIVE])
    broken = settings.model_copy(update={"hurtlex_es": pinned(path)})
    with pytest.raises(MiningError, match="level"):
        LexiconLoader(broken).load()


def write_scam(path: Path, domains: list[str]) -> PinnedFile:
    path.write_text(json.dumps({"domains": domains}), encoding="utf-8")
    return pinned(path)


def test_the_scam_lists_give_confirmed_and_suspicious_domains_in_lowercase(tmp_path: Path) -> None:
    settings = ScamSettings(
        confirmed=write_scam(tmp_path / "c.json", ["Bad.Example", "worse.example"]),
        suspicious=write_scam(tmp_path / "s.json", ["worse.example", "maybe.example"]),
    )
    domains = ScamDomainLoader(settings).load()
    assert domains.confirmed == {"bad.example", "worse.example"}
    assert domains.suspicious == {"maybe.example"}
    assert len(domains) == 3


def test_entries_that_are_not_bare_domains_are_skipped_and_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    good = write_scam(tmp_path / "g.json", ["ok.example"])
    mixed = write_scam(
        tmp_path / "m.json",
        [
            "bad.example",
            "Café.example",
            "ｅｘ.example",
            "bit.ly/2zo2ibr",
            "Bıt.ly/X",
            "dіscord.gift",
            "nodot",
        ],
    )
    domains = ScamDomainLoader(ScamSettings(confirmed=mixed, suspicious=good)).load()
    assert domains.confirmed == {"bad.example", "cafe.example", "ex.example"}
    assert domains.suspicious == {"ok.example"}
    assert "4 entries skipped" in caplog.text
    assert "bit.ly" not in caplog.text


def test_a_scam_list_with_no_domain_at_all_is_refused_by_count(tmp_path: Path) -> None:
    good = write_scam(tmp_path / "g.json", ["ok.example"])
    bad = write_scam(tmp_path / "b.json", ["not a domain at all", "bit.ly/x"])
    with pytest.raises(MiningError, match="none of 2") as error:
        ScamDomainLoader(ScamSettings(confirmed=bad, suspicious=good)).load()
    assert "not a domain at all" not in str(error.value)


def test_a_scam_list_that_is_not_an_object_with_domains_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "l.json"
    path.write_text("[1, 2]", encoding="utf-8")
    good = write_scam(tmp_path / "g.json", ["ok.example"])
    with pytest.raises(MiningError, match="domains"):
        ScamDomainLoader(ScamSettings(confirmed=pinned(path), suspicious=good)).load()


def test_a_file_that_differs_from_its_pin_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("one", encoding="utf-8")
    require_checksum(path, sha256_of(path))
    with pytest.raises(MiningError, match="pins"):
        require_checksum(path, "b" * 64)
    with pytest.raises(MiningError, match="missing"):
        require_checksum(tmp_path / "absent", "b" * 64)


def test_the_seed_reader_accepts_message_ids_only(tmp_path: Path) -> None:
    path = tmp_path / "seeds.jsonl"
    path.write_text(
        '{"message_id": "discord:123:456"}\n\n{"message_id": "discord:123:456"}\n'
        '{"message_id": "discord:abc:def"}\n',
        encoding="utf-8",
    )
    assert SeedIdReader(path).read() == ("discord:123:456", "discord:abc:def")


@pytest.mark.parametrize(
    "line",
    [
        '{"message_id": "discord:1:2", "text": "private words"}',
        '{"message_id": "free text with spaces"}',
        '{"message_id": 5}',
        "private words not json",
        "[1]",
    ],
)
def test_a_seed_line_that_is_not_exactly_a_message_id_is_named_by_number_only(
    tmp_path: Path, line: str
) -> None:
    path = tmp_path / "seeds.jsonl"
    path.write_text('{"message_id": "discord:1:2"}\n' + line + "\n", encoding="utf-8")
    with pytest.raises(MiningError, match="line 2") as error:
        SeedIdReader(path).read()
    assert "private" not in str(error.value)


def test_fold_text_lowercases_and_drops_accents() -> None:
    assert fold_text("ÁRBOL Niño") == "arbol nino"


def test_the_guard_skeleton_undoes_invisible_characters_lookalikes_and_spacing() -> None:
    assert guard_skeleton("s\u200b e x") == "sex"
    assert guard_skeleton("pоrno") == "porno"
    assert guard_skeleton("n1ños") == "ninos"
    assert guard_skeleton("hola mundo") == "hola mundo"
