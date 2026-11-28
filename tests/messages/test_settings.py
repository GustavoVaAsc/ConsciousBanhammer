from pathlib import Path

import pytest
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import ParamsFile
from banhammer.messages import MESSAGES_SECTION, BuildSettings, IngestSettings, MessagesSettings
from messages_params import REPOSITORY_REVISION, UNPINNED, messages_settings, pinned_section

REPO_ROOT = Path(__file__).resolve().parents[2]


def with_override(path: tuple[str, ...], value: object) -> dict[str, object]:
    section = pinned_section()
    target = section
    for key in path[:-1]:
        target = target[key]  # type: ignore[assignment]
    target[path[-1]] = value
    return section


def test_repository_params_satisfy_the_messages_settings() -> None:
    settings = messages_settings()
    assert settings.sampling.max_messages == 50000
    assert {"en", "es"} <= set(settings.language.detector_languages)
    assert settings.dedup.candidate_floor <= settings.dedup.translation_threshold
    assert settings.source.repo_id == "fvdfs41/Discord-Unveiled"
    assert settings.source.revision == REPOSITORY_REVISION
    assert settings.source.license == "CC-BY-4.0"
    assert {"es-ES", "en-US"} <= set(settings.source.selection.locales)


def test_the_repository_params_load_through_the_params_file() -> None:
    settings = ParamsFile(REPO_ROOT / PARAMS_FILE_NAME).section(MESSAGES_SECTION, MessagesSettings)
    assert settings.source.revision == REPOSITORY_REVISION


def test_every_nested_model_rejects_a_missing_key() -> None:
    for path in [
        ("source", "repo_id"),
        ("source", "license"),
        ("source", "listing_timeout"),
        ("source", "download_timeout"),
        ("source", "selection", "max_file_bytes"),
        ("language", "min_length"),
        ("dedup", "k"),
        ("sampling",),
    ]:
        section = pinned_section()
        target = section
        for key in path[:-1]:
            target = target[key]  # type: ignore[assignment]
        del target[path[-1]]
        with pytest.raises(ValidationError, match=path[-1]):
            MessagesSettings.model_validate(section)


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError, match="surprise"):
        MessagesSettings.model_validate(with_override(("dedup", "surprise"), 1))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("source", "revision"), "main"),
        (("source", "revision"), UNPINNED),
        (("source", "license"), ""),
        (("source", "listing_timeout"), 0),
        (("source", "download_timeout"), 0),
        (("source", "selection", "locales"), []),
        (("source", "selection", "locales"), ["es-ES", "es-ES"]),
        (("source", "selection", "locales"), [""]),
        (("source", "selection", "bytes_per_language"), 0),
        (("source", "selection", "max_servers_per_language"), 0),
        (("source", "selection", "max_file_bytes"), 0),
        (("source", "selection", "max_file_bytes"), 8_000_000_001),
        (("source", "etag_timeout"), 0),
        (("language", "min_length"), 0),
        (("language", "confidence"), 0),
        (("language", "confidence"), 1.5),
        (("language", "mixed_confidence"), 0),
        (("language", "detector_languages"), ["en", "pt"]),
        (("language", "detector_languages"), ["en", "es", "es"]),
        (("dedup", "jaccard_threshold"), 0),
        (("dedup", "jaccard_threshold"), 1.1),
        (("dedup", "num_perm"), 0),
        (("dedup", "minhash_seed"), -1),
        (("dedup", "lsh_recall_weight"), 0),
        (("dedup", "lsh_recall_weight"), 1),
        (("dedup", "shingle_size"), 0),
        (("dedup", "k"), 0),
        (("dedup", "chunk_size"), 0),
        (("dedup", "max_group_size_warning"), 0),
        (("dedup", "candidate_floor"), 0.95),
        (("calibration", "band_half_width"), 0),
        (("calibration", "top_count"), -1),
        (("sampling", "max_messages"), 0),
        (("sampling", "window_size"), 0),
        (("sampling", "strata"), 0),
        (("sampling", "max_messages"), 199),
    ],
)
def test_out_of_range_values_are_rejected(path: tuple[str, ...], value: object) -> None:
    with pytest.raises(ValidationError):
        MessagesSettings.model_validate(with_override(path, value))


def test_the_unpinned_error_says_what_to_do() -> None:
    with pytest.raises(ValidationError, match=r"revision not pinned.*commit hash"):
        MessagesSettings.model_validate(with_override(("source", "revision"), UNPINNED))


def test_settings_are_frozen() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        messages_settings().sampling.strata = 3


def test_the_stage_views_ignore_the_keys_of_the_other_stage() -> None:
    section = pinned_section()
    without_raw_dir = {key: value for key, value in section.items() if key != "raw_dir"}
    assert BuildSettings.model_validate(without_raw_dir).output_dir == Path(
        str(section["output_dir"])
    )
    assert IngestSettings.model_validate(section).raw_dir == Path(str(section["raw_dir"]))
    with pytest.raises(ValidationError, match="raw_dir"):
        MessagesSettings.model_validate(without_raw_dir)
