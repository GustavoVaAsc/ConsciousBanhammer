import datetime
import time
from datetime import timedelta
from pathlib import Path

import pytest

from banhammer.core.constants import Language, SanctionKind
from banhammer.rules.constants import MAX_RULESET_FILE_BYTES, RuleType
from banhammer.rules.errors import RulesError, RulesetFormatError
from banhammer.rules.loader import RuleCorpusLoader

RULE_BLOCK = """\
  - rule_id: {rule_id}
    ruleset_id: {ruleset_id}
    text: {text}
    rule_type: conduct
    discretion_flag: false
"""

HEADER = """\
ruleset_id: {ruleset_id}
platform: reddit
language: {language}
source_url: https://www.reddit.com/r/{ruleset_id}/about/rules
harvest_date: 2026-11-02
terms_note: Public rule page, quoted for research.
rules:
"""


def ruleset_text(
    ruleset_id: str = "askspain",
    rules: tuple[tuple[str, str], ...] = (("askspain-01", "No insults."),),
    language: str = "es",
) -> str:
    blocks = "".join(RULE_BLOCK.format(rule_id=i, ruleset_id=ruleset_id, text=t) for i, t in rules)
    return HEADER.format(ruleset_id=ruleset_id, language=language) + blocks


def write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_ruleset_file_loads_into_a_validated_ruleset(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", ruleset_text())
    ruleset = RuleCorpusLoader().load_ruleset(path)
    assert ruleset.ruleset_id == "askspain"
    assert ruleset.language is Language.ES
    assert ruleset.harvest_date == datetime.date(2026, 11, 2)
    assert ruleset.rules[0].rule_type is RuleType.CONDUCT


def test_spanish_text_with_accents_survives_loading(tmp_path: Path) -> None:
    text = ruleset_text(rules=(("askspain-01", "No se permiten insultos ni descalificaciones."),))
    path = write(tmp_path, "askspain.yaml", text.replace("insultos", "ofensas más duras"))
    assert "más duras" in RuleCorpusLoader().load_ruleset(path).rules[0].text


def test_a_directory_loads_every_yaml_file_and_ignores_other_files(tmp_path: Path) -> None:
    write(tmp_path, "b.yaml", ruleset_text("b", (("b-1", "Rule b."),), "en"))
    write(tmp_path, "a.yaml", ruleset_text("a", (("a-1", "Rule a."),), "en"))
    write(tmp_path, "README.md", "not a ruleset")
    corpus = RuleCorpusLoader().load_directory(tmp_path)
    assert [ruleset.ruleset_id for ruleset in corpus.rulesets] == ["a", "b"]


def test_a_missing_directory_is_reported(tmp_path: Path) -> None:
    with pytest.raises(RulesetFormatError, match="missing"):
        RuleCorpusLoader().load_directory(tmp_path / "missing")


def test_a_directory_without_rulesets_is_reported(tmp_path: Path) -> None:
    write(tmp_path, "notes.txt", "nothing")
    with pytest.raises(RulesetFormatError, match=r"no \.yaml"):
        RuleCorpusLoader().load_directory(tmp_path)


def test_the_file_name_must_equal_the_ruleset_id(tmp_path: Path) -> None:
    path = write(tmp_path, "other.yaml", ruleset_text())
    with pytest.raises(RulesetFormatError, match=r"other\.yaml.*askspain"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_rule_naming_another_ruleset_is_reported_with_the_file(tmp_path: Path) -> None:
    text = ruleset_text().replace(
        "    ruleset_id: askspain\n    text", "    ruleset_id: mexico\n    text"
    )
    path = write(tmp_path, "askspain.yaml", text)
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml.*mexico"):
        RuleCorpusLoader().load_ruleset(path)


def test_an_unknown_rule_type_is_reported_with_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", ruleset_text().replace("conduct", "spam"))
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml.*rule_type"):
        RuleCorpusLoader().load_ruleset(path)


def test_empty_rule_text_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", ruleset_text(rules=(("askspain-01", "''"),)))
    with pytest.raises(RulesetFormatError, match="text"):
        RuleCorpusLoader().load_ruleset(path)


def test_duplicate_rule_ids_in_one_file_are_reported(tmp_path: Path) -> None:
    text = ruleset_text(rules=(("askspain-01", "A."), ("askspain-01", "B.")))
    path = write(tmp_path, "askspain.yaml", text)
    with pytest.raises(RulesetFormatError, match="askspain-01"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_duplicate_key_in_the_yaml_is_reported_not_silently_overridden(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", ruleset_text() + "    text: Second text.\n")
    with pytest.raises(RulesetFormatError, match=r"duplicate key 'text'"):
        RuleCorpusLoader().load_ruleset(path)


def test_malformed_yaml_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", "ruleset_id: [unclosed\n")
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_file_that_is_not_a_mapping_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", "- just\n- a list\n")
    with pytest.raises(RulesetFormatError, match="mapping"):
        RuleCorpusLoader().load_ruleset(path)


def test_an_unreadable_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "askspain.yaml"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml"):
        RuleCorpusLoader().load_ruleset(path)


def test_python_objects_in_yaml_are_not_constructed(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", "ruleset_id: !!python/object:os.system {}\n")
    with pytest.raises(RulesetFormatError):
        RuleCorpusLoader().load_ruleset(path)


def test_a_file_cannot_take_a_rule_id_of_another_file(tmp_path: Path) -> None:
    write(tmp_path, "a.yaml", ruleset_text("a", (("a-1", "Rule a."),), "en"))
    write(tmp_path, "b.yaml", ruleset_text("b", (("a-1", "Rule b."),), "en"))
    with pytest.raises(RulesetFormatError, match=r"b\.yaml.*a-1"):
        RuleCorpusLoader().load_directory(tmp_path)


def test_every_loader_error_is_a_rules_error(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", "- list\n")
    with pytest.raises(RulesError):
        RuleCorpusLoader().load_ruleset(path)


ANCHORED_RULE = (
    "  - &base\n    rule_id: askspain-01\n    ruleset_id: askspain\n    text: No insults.\n"
    "    rule_type: conduct\n    discretion_flag: false\n"
)


@pytest.mark.parametrize(
    ("tail", "problem"),
    [
        ("", "anchor"),
        ("  - *base\n", "anchor"),
        ("  - <<: *base\n    rule_id: askspain-02\n    text: Be kind.\n", "anchor"),
    ],
    ids=["anchor alone", "alias", "merge with alias"],
)
def test_anchors_aliases_and_merge_keys_are_refused_with_the_file_name(
    tmp_path: Path, tail: str, problem: str
) -> None:
    text = ruleset_text().split("rules:\n")[0] + "rules:\n" + ANCHORED_RULE + tail
    path = write(tmp_path, "askspain.yaml", text)
    with pytest.raises(RulesetFormatError, match=rf"askspain\.yaml.*{problem}"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_merge_key_without_an_alias_is_refused(tmp_path: Path) -> None:
    text = ruleset_text().replace(
        "    discretion_flag: false\n", "    discretion_flag: false\n    <<: {text: Be kind.}\n"
    )
    with pytest.raises(RulesetFormatError, match="merge"):
        RuleCorpusLoader().load_ruleset(write(tmp_path, "askspain.yaml", text))


def alias_bomb(depth: int, fanout: int = 9) -> str:
    lines = [f"l0: &l0 [{', '.join(['boom'] * fanout)}]"]
    lines += [
        f"l{level}: &l{level} [{', '.join([f'*l{level - 1}'] * fanout)}]"
        for level in range(1, depth)
    ]
    return "\n".join(lines) + "\n"


def test_a_small_alias_bomb_fails_fast_and_its_message_stays_small(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", alias_bomb(30))
    started = time.monotonic()
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml") as caught:
        RuleCorpusLoader().load_ruleset(path)
    assert time.monotonic() - started < 2
    assert len(str(caught.value)) < 500
    assert "boom" not in str(caught.value)


def test_a_bomb_hidden_in_a_valid_looking_ruleset_fails_the_same_way(tmp_path: Path) -> None:
    text = ruleset_text() + alias_bomb(30).replace("l0:", "extra:", 1)
    path = write(tmp_path, "askspain.yaml", text)
    with pytest.raises(RulesetFormatError, match=r"alias|anchor"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_document_nested_too_deep_is_a_format_error_not_a_recursion_error(
    tmp_path: Path,
) -> None:
    path = write(tmp_path, "askspain.yaml", "x: " + "[" * 200_000 + "]" * 200_000 + "\n")
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml.*nested"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_file_over_the_byte_limit_is_refused_before_it_is_parsed(tmp_path: Path) -> None:
    path = tmp_path / "askspain.yaml"
    path.write_bytes(b"#" * (MAX_RULESET_FILE_BYTES + 1))
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml.*larger"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_file_at_the_byte_limit_is_still_read(tmp_path: Path) -> None:
    padding = "#" * (MAX_RULESET_FILE_BYTES - len(ruleset_text().encode("utf-8")) - 1) + "\n"
    path = write(tmp_path, "askspain.yaml", ruleset_text() + padding)
    assert path.stat().st_size == MAX_RULESET_FILE_BYTES
    assert RuleCorpusLoader().load_ruleset(path).ruleset_id == "askspain"


def test_a_rule_id_that_does_not_start_with_its_ruleset_id_is_refused(tmp_path: Path) -> None:
    text = ruleset_text(rules=(("reddit-mentalhealth-07", "Claims a crisis rule."),))
    path = write(tmp_path, "askspain.yaml", text)
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml.*dash and a number"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_long_foreign_rule_id_is_clipped_in_the_error(tmp_path: Path) -> None:
    text = ruleset_text(rules=(("z" * 5000, "Long id."),))
    path = write(tmp_path, "askspain.yaml", text)
    with pytest.raises(RulesetFormatError) as caught:
        RuleCorpusLoader().load_ruleset(path)
    assert len(str(caught.value)) < 600


def test_every_curated_rule_id_starts_with_the_id_of_its_ruleset() -> None:
    corpus = RuleCorpusLoader().load_directory(Path(__file__).resolve().parents[2] / "rulesets")
    assert all(
        rule.rule_id.startswith(f"{ruleset.ruleset_id}-")
        for ruleset in corpus.rulesets
        for rule in ruleset.rules
    )


LADDER_BLOCK = """\
sanctions:
  prior_band_floors: [0, 2]
  timeouts:
    1: [content_action, PT30M]
    2: [PT30M, P3D]
    3: [P3D, ban]
"""


def with_sanctions(block: str) -> str:
    return ruleset_text().replace("rules:\n", block + "rules:\n", 1)


def test_a_ruleset_without_a_sanctions_block_has_no_ladder(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", ruleset_text())
    assert RuleCorpusLoader().load_ruleset(path).sanctions is None


def test_a_sanctions_block_loads_as_the_ladder_of_the_ruleset(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", with_sanctions(LADDER_BLOCK))
    ladder = RuleCorpusLoader().load_ruleset(path).sanctions
    assert ladder is not None
    assert ladder.prior_band_floors == (0, 2)
    assert [cell.order_key[1] for cell in ladder.timeouts[2]] == [
        timedelta(minutes=30),
        timedelta(days=3),
    ]
    assert ladder.timeouts[3][1].kind is SanctionKind.BAN


@pytest.mark.parametrize(
    ("block", "problem"),
    [
        (LADDER_BLOCK.replace("[P3D, ban]", "[P3D, human_review]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, remove_and_point_to_help]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, no_action]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, three days]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, P0D]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, 259200]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[P3D, PT30M]"), "monoton"),
        (LADDER_BLOCK.replace("[0, 2]", "[1, 2]"), "start at 0"),
        (LADDER_BLOCK.replace("    3: [P3D, ban]\n", ""), "severities"),
        (LADDER_BLOCK + "  note: strict\n", "note"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, P29D]"), "ban"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, P1W]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, P\u0661D]"), "duration"),
        (LADDER_BLOCK.replace("[PT30M, P3D]", "[PT30M, P1DT]"), "duration"),
        (LADDER_BLOCK.replace("[0, 2]", "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]"), "at most"),
    ],
    ids=[
        "human_review",
        "remove_and_point_to_help",
        "no_action",
        "words",
        "zero length",
        "bare number",
        "non-monotone",
        "first floor not zero",
        "severity 3 missing",
        "unknown key",
        "over 28 days",
        "weeks",
        "arabic-indic digit",
        "T without a component",
        "eleven bands",
    ],
)
def test_a_bad_sanctions_block_fails_the_load_naming_the_file(
    tmp_path: Path, block: str, problem: str
) -> None:
    path = write(tmp_path, "askspain.yaml", with_sanctions(block))
    with pytest.raises(RulesetFormatError, match=rf"askspain\.yaml.*sanctions.*{problem}"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_sanctions_block_must_be_a_mapping(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", with_sanctions("sanctions: strict\n"))
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml.*sanctions"):
        RuleCorpusLoader().load_ruleset(path)


def test_a_huge_yaml_problem_is_clipped_in_the_error(tmp_path: Path) -> None:
    tag = "!!python/object:" + "A" * 500_000
    path = write(tmp_path, "askspain.yaml", f"ruleset_id: {tag} {{}}\n")
    with pytest.raises(RulesetFormatError, match=r"askspain\.yaml") as caught:
        RuleCorpusLoader().load_ruleset(path)
    assert len(str(caught.value)) < 300


def test_a_ruleset_without_a_single_subject_has_none(tmp_path: Path) -> None:
    path = write(tmp_path, "askspain.yaml", ruleset_text())
    assert RuleCorpusLoader().load_ruleset(path).single_subject is None


def test_a_single_subject_line_loads_as_the_subject_of_the_ruleset(tmp_path: Path) -> None:
    text = ruleset_text().replace("rules:\n", "single_subject: questions about Spain\nrules:\n", 1)
    path = write(tmp_path, "askspain.yaml", text)
    assert RuleCorpusLoader().load_ruleset(path).single_subject == "questions about Spain"


def test_only_the_curated_single_subject_communities_name_a_subject() -> None:
    corpus = RuleCorpusLoader().load_directory(Path(__file__).resolve().parents[2] / "rulesets")
    named = {r.ruleset_id: r.single_subject for r in corpus.rulesets if r.single_subject}
    assert named == {
        "reddit-askhistorians": "history questions and answers",
        "stackoverflow-es": "programming questions and answers",
    }
