import json
from pathlib import Path

import pytest

from banhammer.messages import ServerRecord, SourceFormatError, read_server_index


def write(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "servers.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_only_the_id_and_the_locale_of_each_server_are_kept(tmp_path: Path) -> None:
    document = [
        {"id": "100", "preferred_locale": "es-ES", "name": "Name", "description": "text"},
        {"id": "200", "preferred_locale": "NA", "keywords": ["a"]},
    ]
    assert read_server_index(write(tmp_path, document)) == [
        ServerRecord(id="100", preferred_locale="es-ES"),
        ServerRecord(id="200", preferred_locale="NA"),
    ]
    assert set(ServerRecord.model_fields) == {"id", "preferred_locale"}


@pytest.mark.parametrize(
    "document",
    [
        {"id": "1", "preferred_locale": "es-ES"},
        [{"id": "1"}],
        [{"preferred_locale": "es-ES"}],
        [{"id": "1/../x", "preferred_locale": "es-ES"}],
        [{"id": "*", "preferred_locale": "es-ES"}],
        [{"id": "", "preferred_locale": "es-ES"}],
        [{"id": 1, "preferred_locale": "es-ES"}],
        [{"id": "\u0661\u0662\u0663", "preferred_locale": "es-ES"}],
        [{"id": "123\n", "preferred_locale": "es-ES"}],
        [{"id": "1", "preferred_locale": "x" * 17}],
    ],
)
def test_a_malformed_index_is_a_source_format_error_without_the_values(
    tmp_path: Path, document: object
) -> None:
    with pytest.raises(SourceFormatError, match=r"servers\.json is invalid") as raised:
        read_server_index(write(tmp_path, document))
    assert "1/../x" not in str(raised.value)


def test_an_unreadable_or_non_json_file_is_a_source_format_error(tmp_path: Path) -> None:
    with pytest.raises(SourceFormatError, match="cannot read"):
        read_server_index(tmp_path / "absent.json")
    broken = tmp_path / "servers.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SourceFormatError, match="invalid"):
        read_server_index(broken)
