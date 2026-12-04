import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from banhammer.core.constants import Language
from banhammer.messages import (
    CLANDESTINO_RATING_FIELD,
    AnnotatorMajority,
    ExternalColumns,
    ExternalDrawSettings,
    ExternalFile,
    ExternalSampler,
    ExternalSet,
    ExternalSetAdapter,
    ExternalSetError,
    ExternalSetSettings,
    IdsOnlyFileError,
    MinorSexualGuard,
)

SHA = "a" * 64
PLACEHOLDER = "0" * 64


def settings(**options: object) -> ExternalSetSettings:
    name = str(options.get("name", "s.csv"))
    ai = options.get("ai")
    thread = options.get("thread")
    return ExternalSetSettings(
        language=Language.ES,
        license="MIT",
        license_note=None,
        files=(
            ExternalFile(url=f"https://example.org/{name}", sha256=SHA, max_bytes=1000, name=name),
        ),
        columns=ExternalColumns(
            text=str(options.get("text", "text")),
            source_id=options.get("source_id", "id"),  # type: ignore[arg-type]
            label=options.get("label", "toxic"),  # type: ignore[arg-type]
            annotator_majority=options.get("majority"),  # type: ignore[arg-type]
            thread=thread,  # type: ignore[arg-type]
            ai_generated=ai,  # type: ignore[arg-type]
        ),
        ai_values=("true",) if ai else (),
        drop_unlabelled=bool(options.get("drop_unlabelled", False)),
        pseudo_thread_rows=None if thread else options.get("pseudo_thread_rows", 2),  # type: ignore[arg-type]
        draw=ExternalDrawSettings(toxic_from=0.5, toxic_quota=2, other_quota=1),
    )


def adapter(config: ExternalSetSettings | None = None) -> ExternalSetAdapter:
    return ExternalSetAdapter(ExternalSet.CLANDESTINO, config or settings(), MinorSexualGuard())


def write_csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "s.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_adapter_keeps_only_the_fields_the_pool_needs(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "id,text,toxic,author\n1,hola,0.9,someone\n2,adios,0.1,other\n")
    table = adapter().candidates([path])
    assert table.columns == ["source_key", "label", "thread", "ai_generated"]
    assert table["source_key"].to_list() == ["1", "2"]


def test_the_text_is_read_in_a_second_pass_for_the_drawn_keys_only(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "id,text,toxic\n1,hola,0.9\n2,adios,0.1\n3,gracias,0.2\n")
    texts = adapter().texts([path], pl.Series(["1", "3"]))
    assert dict(zip(texts["source_key"], texts["text"], strict=True)) == {
        "1": "hola",
        "3": "gracias",
    }


def test_the_adapter_drops_and_counts_blank_and_oversize_texts(tmp_path: Path) -> None:
    long = "x" * 5000
    path = write_csv(tmp_path, f"id,text,toxic\n1,hola,0.9\n2,   ,0.1\n3,{long},0.1\n")
    reader = adapter()
    assert reader.candidates([path]).height == 1
    assert (reader.rows, reader.dropped_blank, reader.dropped_oversize) == (3, 1, 1)


def test_a_file_without_text_is_refused_and_never_hydrated(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "id,toxic\n1,0.9\n2,0.1\n")
    with pytest.raises(IdsOnlyFileError):
        adapter().candidates([path])


def test_a_missing_configured_column_is_named_without_values(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "id,text\n1,hola\n")
    with pytest.raises(ExternalSetError, match="toxic"):
        adapter().candidates([path])


def test_an_unreadable_file_is_reported_without_its_content(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text('{"text": "secret words"}\n{"text": \n', encoding="utf-8")
    with pytest.raises(ExternalSetError) as error:
        adapter(settings(name="s.json", label=None)).candidates([path])
    assert "secret" not in str(error.value)


def test_messages_that_join_sexual_content_and_minors_are_dropped_and_counted(
    tmp_path: Path,
) -> None:
    rows = "id,text,toxic\n1,hola amigo,0.9\n2,porno infantil aqui,0.9\n3,s e x con niños,0.9\n"
    reader = adapter()
    kept = reader.candidates([write_csv(tmp_path, rows)])
    assert kept["source_key"].to_list() == ["1"]
    assert reader.minor_excluded == 2


def test_a_label_that_does_not_parse_counts_as_unlabelled_and_can_be_dropped(
    tmp_path: Path,
) -> None:
    path = write_csv(tmp_path, "id,text,toxic\n1,hola,1\n2,adios,NA\n3,gracias,0\n")
    keeping = adapter()
    assert keeping.candidates([path]).height == 3
    assert (keeping.unlabelled, keeping.dropped_unlabelled) == (1, 0)
    dropping = adapter(settings(drop_unlabelled=True))
    assert dropping.candidates([path])["source_key"].to_list() == ["1", "3"]
    assert (dropping.unlabelled, dropping.dropped_unlabelled) == (1, 1)


def annotators(*ratings: int) -> list[dict[str, object]]:
    return [
        {"Annotator": f"a{index}", CLANDESTINO_RATING_FIELD: r} for index, r in enumerate(ratings)
    ]


def majority_settings() -> ExternalSetSettings:
    rule = AnnotatorMajority(
        annotators="Annotators", harmful_from=4, benign_to=2, min_annotators=3, min_share=0.5
    )
    return settings(
        text="Sentence",
        source_id="Key",
        label=None,
        majority=rule,
        drop_unlabelled=True,
        name="s.json",
    )


def test_the_annotator_majority_labels_toxic_benign_and_leaves_the_rest_out(
    tmp_path: Path,
) -> None:
    records = [
        {"Key": "toxic", "Sentence": "uno", "Annotators": annotators(5, 4, 4, 1)},
        {"Key": "benign", "Sentence": "dos", "Annotators": annotators(1, 2, 2, 5)},
        {"Key": "split", "Sentence": "tres", "Annotators": annotators(5, 1)},
        {"Key": "middle", "Sentence": "cuatro", "Annotators": annotators(3, 3, 3)},
        {"Key": "few", "Sentence": "cinco", "Annotators": annotators(5, 5)},
        {"Key": "exactly half", "Sentence": "seis", "Annotators": annotators(4, 4, 1, 1)},
    ]
    path = tmp_path / "s.json"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    reader = adapter(majority_settings())
    table = reader.candidates([path])
    assert dict(zip(table["source_key"], table["label"], strict=True)) == {
        "toxic": 1.0,
        "benign": 0.0,
    }
    assert (reader.unlabelled, reader.dropped_unlabelled) == (4, 4)


def test_the_ai_flag_marks_the_rows_that_are_training_only(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "id,text,toxic,ai\n1,hola,1,True\n2,adios,0,False\n")
    table = adapter(settings(ai="ai")).candidates([path])
    assert table["ai_generated"].to_list() == [True, False]


def test_a_haternet_file_is_read_with_its_separator_and_a_separator_inside_the_text(
    tmp_path: Path,
) -> None:
    path = tmp_path / "labeled.txt"
    path.write_text("1;||;hola;||;1\n2;||;a;||;b;||;0\n", encoding="utf-8")
    config = settings(name="labeled.txt", source_id=None, label="label")
    reader = adapter(config)
    table = reader.candidates([path])
    assert table["label"].to_list() == [1.0, 0.0]
    assert reader.texts([path], pl.Series(["1"]))["text"].to_list() == ["a;||;b"]


def test_a_haternet_line_without_the_separators_is_named_by_number_only(tmp_path: Path) -> None:
    path = tmp_path / "labeled.txt"
    path.write_text("1;||;hola;||;1\nthis line is private text\n", encoding="utf-8")
    config = settings(name="labeled.txt", source_id=None, label="label")
    with pytest.raises(ExternalSetError, match=r"\[2\]") as error:
        adapter(config).candidates([path])
    assert "private" not in str(error.value)


def test_a_real_thread_column_is_kept_and_a_missing_thread_falls_back_to_the_key(
    tmp_path: Path,
) -> None:
    path = write_csv(tmp_path, "id,text,toxic,conversation\n1,hola,1,c1\n2,adios,0,c1\n3,x y,0,\n")
    table = adapter(settings(thread="conversation")).candidates([path])
    assert table["thread"].to_list() == ["c1", "c1", "3"]


def test_pseudo_threads_are_blocks_of_the_configured_size_whatever_the_row_order(
    tmp_path: Path,
) -> None:
    rows = [f"{index},text {index},0.9" for index in range(10)]
    forward = write_csv(tmp_path, "id,text,toxic\n" + "\n".join(rows) + "\n")
    config = settings(pseudo_thread_rows=4)
    first = adapter(config).candidates([forward])
    sizes = first.group_by("thread").len()["len"].sort().to_list()
    assert sizes == [2, 4, 4]
    backward = write_csv(tmp_path, "id,text,toxic\n" + "\n".join(reversed(rows)) + "\n")
    second = adapter(config).candidates([backward])
    assert dict(zip(first["source_key"], first["thread"], strict=True)) == dict(
        zip(second["source_key"], second["thread"], strict=True)
    )


def test_a_set_needs_a_thread_column_or_a_block_size_and_never_both() -> None:
    config = settings()
    with pytest.raises(ValueError, match="thread"):
        ExternalSetSettings.model_validate(config.model_dump() | {"pseudo_thread_rows": None})
    columns = config.columns.model_dump() | {"thread": "t"}
    with pytest.raises(ValueError, match="thread"):
        ExternalSetSettings.model_validate(config.model_dump() | {"columns": columns})


def test_the_ai_values_need_an_ai_column() -> None:
    with pytest.raises(ValueError, match="ai_values"):
        ExternalSetSettings.model_validate(settings().model_dump() | {"ai_values": ("true",)})


def test_a_url_must_be_https() -> None:
    with pytest.raises(ValueError, match="https"):
        ExternalFile(url="http://example.org/f.csv", sha256=SHA, max_bytes=1, name="f.csv")


def test_a_placeholder_checksum_is_refused() -> None:
    with pytest.raises(ValueError, match="not pinned"):
        ExternalFile(url="https://example.org/f.csv", sha256=PLACEHOLDER, max_bytes=1, name="f.csv")


def test_a_label_column_and_an_annotator_majority_exclude_each_other() -> None:
    rule = AnnotatorMajority(
        annotators="a", harmful_from=4, benign_to=2, min_annotators=3, min_share=0.5
    )
    with pytest.raises(ValueError, match="not both"):
        ExternalColumns(
            text="t",
            source_id=None,
            label="l",
            annotator_majority=rule,
            thread=None,
            ai_generated=None,
        )


def table_of(labels: list[float], keys: list[str] | None = None) -> pl.DataFrame:
    keys = keys or [str(index) for index in range(len(labels))]
    return pl.DataFrame(
        {
            "source_key": keys,
            "label": labels,
            "thread": keys,
            "ai_generated": [False] * len(labels),
        }
    )


def test_the_sampler_records_the_probability_of_each_draw() -> None:
    table = table_of([0.9] * 5 + [0.1] * 5)
    drawn = ExternalSampler(np.random.default_rng(0)).draw(table, settings().draw)
    toxic = drawn.filter(pl.col("label") > 0.5)
    other = drawn.filter(pl.col("label") < 0.5)
    assert toxic.height == 2
    assert toxic["draw_probability"].to_list() == [pytest.approx(2 / 5)] * 2
    assert other.height == 1
    assert other["draw_probability"].to_list() == [pytest.approx(1 / 5)]


def test_a_quota_that_covers_its_group_takes_it_whole() -> None:
    drawn = ExternalSampler(np.random.default_rng(0)).draw(
        table_of([0.9, 0.8], ["a", "b"]), settings().draw
    )
    assert drawn.height == 2
    assert set(drawn["draw_probability"]) == {1.0}


def test_a_quota_above_the_supply_of_the_others_takes_them_all_with_probability_one() -> None:
    draw = ExternalDrawSettings(toxic_from=0.5, toxic_quota=1, other_quota=100)
    drawn = ExternalSampler(np.random.default_rng(0)).draw(table_of([0.9, 0.9, 0.1, 0.0]), draw)
    other = drawn.filter(pl.col("label") < 0.5)
    assert other.height == 2
    assert set(other["draw_probability"]) == {1.0}


def test_a_repeated_key_is_found_before_any_row_is_dropped(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "id,text,toxic\n1,fine text,1\n1, ,0\n2,other,0\n")
    with pytest.raises(ExternalSetError, match=r"2 row\(s\) share a source key"):
        adapter().candidates([path])
