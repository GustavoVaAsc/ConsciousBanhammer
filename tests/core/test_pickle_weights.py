import hashlib
import json
import re
import socket
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from banhammer.core.constants import (
    CONVERSION_MANIFEST_FILE_NAME,
    PICKLE_ONLY_WEIGHTS,
    PICKLE_WEIGHTS_FILE_NAME,
    SAFETENSORS_WEIGHTS_FILE_NAME,
    UNRECORDED_SHA256,
    PickleWeightsPin,
)
from banhammer.core.errors import (
    ConvertedSnapshotError,
    InvalidPickleWeightsError,
    ModelSnapshotError,
    UnrecordedWeightsHashError,
    WeightsHashMismatchError,
)
from banhammer.core.model_snapshot import verify_snapshot
from banhammer.core.pickle_weights import PickleWeightsConverter

MODEL = "org/pickle-only"
REVISION = "a" * 40
CALLS: list[str] = []


class Evil:
    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (CALLS.append, ("executed",))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_weights(directory: Path, payload: object) -> Path:
    path = directory / PICKLE_WEIGHTS_FILE_NAME
    torch.save(payload, path)
    return path


def tiny_state() -> dict[str, torch.Tensor]:
    return {"w": torch.arange(6.0).reshape(2, 3), "b": torch.ones(3)}


def config_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "config"
    directory.mkdir()
    (directory / "config.json").write_text('{"hidden_size": 3}', encoding="utf-8")
    return directory


def make(tmp_path: Path, log: list[str], sha256: str | None = None) -> PickleWeightsConverter:
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    weights = write_weights(source, tiny_state())
    config = config_dir(tmp_path)

    def fetch_config(model: str, revision: str) -> Path:
        log.append(f"config {model} {revision}")
        return config

    def fetch_weights(model: str, revision: str, staging: Path) -> Path:
        log.append(f"weights {model} {revision}")
        copy = staging / PICKLE_WEIGHTS_FILE_NAME
        copy.write_bytes(weights.read_bytes())
        return copy

    pin = PickleWeightsPin(REVISION, sha256 or sha256_of(weights))
    return PickleWeightsConverter(tmp_path / "converted", {MODEL: pin}, fetch_config, fetch_weights)


def test_a_tiny_pickle_is_converted_to_a_safetensors_snapshot(tmp_path: Path) -> None:
    weights = write_weights(tmp_path, tiny_state())
    target = tmp_path / "converted" / "snapshot"
    PickleWeightsConverter.convert(weights, sha256_of(weights), config_dir(tmp_path), target)
    assert load_file(target / SAFETENSORS_WEIGHTS_FILE_NAME).keys() == {"w", "b"}
    assert torch.equal(load_file(target / SAFETENSORS_WEIGHTS_FILE_NAME)["w"], tiny_state()["w"])
    assert (target / "config.json").is_file()
    assert not (target / PICKLE_WEIGHTS_FILE_NAME).exists()
    verify_snapshot(target)


def test_a_wrong_hash_fails_before_the_pickle_is_read_and_leaves_nothing(tmp_path: Path) -> None:
    weights = write_weights(tmp_path, Evil())
    target = tmp_path / "converted" / "snapshot"
    with pytest.raises(WeightsHashMismatchError):
        PickleWeightsConverter.convert(weights, "f" * 64, config_dir(tmp_path), target)
    assert CALLS == []
    assert not target.exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"w": torch.ones(2), "step": 3},
        {"state_dict": {"w": torch.ones(2)}},
        torch.ones(2),
        [torch.ones(2)],
        {1: torch.ones(2)},
    ],
    ids=["non-tensor-value", "nested-dict", "bare-tensor", "list", "non-string-key"],
)
def test_anything_but_a_flat_dict_of_tensors_is_refused(tmp_path: Path, payload: object) -> None:
    weights = write_weights(tmp_path, payload)
    target = tmp_path / "converted" / "snapshot"
    with pytest.raises(InvalidPickleWeightsError):
        PickleWeightsConverter.convert(weights, sha256_of(weights), config_dir(tmp_path), target)
    assert not target.exists()


def test_a_pickle_that_runs_code_is_refused_by_weights_only_loading(tmp_path: Path) -> None:
    CALLS.clear()
    weights = write_weights(tmp_path, {"w": Evil()})
    with pytest.raises(InvalidPickleWeightsError):
        PickleWeightsConverter.convert(
            weights, sha256_of(weights), config_dir(tmp_path), tmp_path / "converted" / "snapshot"
        )
    assert CALLS == []


def test_a_file_that_is_not_a_pickle_at_all_is_refused(tmp_path: Path) -> None:
    weights = tmp_path / PICKLE_WEIGHTS_FILE_NAME
    weights.write_bytes(b"not a checkpoint")
    with pytest.raises(InvalidPickleWeightsError):
        PickleWeightsConverter.convert(
            weights, sha256_of(weights), config_dir(tmp_path), tmp_path / "converted" / "snapshot"
        )


def test_the_regular_snapshot_check_still_refuses_a_pickle(tmp_path: Path) -> None:
    write_weights(tmp_path, tiny_state())
    with pytest.raises(ModelSnapshotError, match="outside the allowed patterns"):
        verify_snapshot(tmp_path)


def test_prepare_converts_with_no_network_and_reuses_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a socket was opened")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    log: list[str] = []
    prepared = make(tmp_path, log)
    first = prepared.prepare(MODEL, REVISION)
    second = prepared.prepare(MODEL, REVISION)
    assert first == second
    assert (first / SAFETENSORS_WEIGHTS_FILE_NAME).is_file()
    assert log == [f"config {MODEL} {REVISION}", f"weights {MODEL} {REVISION}"]


def test_an_unrecorded_hash_is_an_explicit_error_before_any_download(tmp_path: Path) -> None:
    log: list[str] = []
    unrecorded = make(tmp_path, log, UNRECORDED_SHA256)
    with pytest.raises(UnrecordedWeightsHashError, match=MODEL):
        unrecorded.prepare(MODEL, REVISION)
    assert log == []


def test_a_revision_other_than_the_pinned_one_is_refused(tmp_path: Path) -> None:
    other = make(tmp_path, [], "b" * 64)
    with pytest.raises(ModelSnapshotError, match="revision"):
        other.prepare(MODEL, "c" * 40)


def test_handles_only_the_models_with_a_pin(tmp_path: Path) -> None:
    pinned = make(tmp_path, [], "b" * 64)
    assert pinned.handles(MODEL)
    assert not pinned.handles("org/other")


def test_the_recorded_pins_are_full_commits_and_recorded_lowercase_hex_hashes() -> None:
    assert set(PICKLE_ONLY_WEIGHTS) == {
        "microsoft/mdeberta-v3-base",
        "jhu-clsp/mmBERT-base",
        "unitary/multilingual-toxic-xlm-roberta",
    }
    for pin in PICKLE_ONLY_WEIGHTS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", pin.revision)
        assert re.fullmatch(r"[0-9a-f]{64}", pin.sha256)
        assert pin.sha256 != UNRECORDED_SHA256


def test_conversion_records_the_source_hash_and_the_hash_of_every_file(tmp_path: Path) -> None:
    weights = write_weights(tmp_path, tiny_state())
    target = tmp_path / "converted" / "snapshot"
    PickleWeightsConverter.convert(weights, sha256_of(weights), config_dir(tmp_path), target)
    manifest = json.loads((target / CONVERSION_MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == sha256_of(weights)
    assert set(manifest["files"]) == {"config.json", SAFETENSORS_WEIGHTS_FILE_NAME}
    for name, digest in manifest["files"].items():
        assert digest == sha256_of(target / name)


def prepared(tmp_path: Path) -> tuple[PickleWeightsConverter, Path]:
    converter = make(tmp_path, [])
    return converter, converter.prepare(MODEL, REVISION)


@pytest.mark.parametrize("name", [SAFETENSORS_WEIGHTS_FILE_NAME, "config.json"])
def test_a_converted_file_changed_after_conversion_is_refused_on_reuse(
    tmp_path: Path, name: str
) -> None:
    converter, target = prepared(tmp_path)
    (target / name).write_bytes(b"tampered")
    with pytest.raises(ConvertedSnapshotError, match="differ"):
        converter.prepare(MODEL, REVISION)


def test_a_file_added_to_a_converted_snapshot_is_refused_on_reuse(tmp_path: Path) -> None:
    converter, target = prepared(tmp_path)
    (target / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ConvertedSnapshotError, match="differ"):
        converter.prepare(MODEL, REVISION)


def test_a_nested_file_named_like_the_manifest_is_refused_on_reuse(tmp_path: Path) -> None:
    converter, target = prepared(tmp_path)
    (target / "sub").mkdir()
    (target / "sub" / CONVERSION_MANIFEST_FILE_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(ConvertedSnapshotError, match="differ"):
        converter.prepare(MODEL, REVISION)


def test_the_converted_snapshot_is_private(tmp_path: Path) -> None:
    _, target = prepared(tmp_path)
    assert target.stat().st_mode & 0o777 == 0o700


def test_a_missing_or_unreadable_manifest_is_refused_on_reuse(tmp_path: Path) -> None:
    converter, target = prepared(tmp_path)
    manifest = target / CONVERSION_MANIFEST_FILE_NAME
    manifest.write_text("not json", encoding="utf-8")
    with pytest.raises(ConvertedSnapshotError, match=r"conversion\.json"):
        converter.prepare(MODEL, REVISION)
    manifest.unlink()
    with pytest.raises(ConvertedSnapshotError):
        converter.prepare(MODEL, REVISION)


def test_a_snapshot_converted_from_another_file_than_the_pin_is_refused(tmp_path: Path) -> None:
    prepared(tmp_path)
    other_pin = PickleWeightsConverter(
        tmp_path / "converted", {MODEL: PickleWeightsPin(REVISION, "c" * 64)}
    )
    with pytest.raises(ConvertedSnapshotError, match="recorded"):
        other_pin.prepare(MODEL, REVISION)


def test_a_failed_conversion_leaves_no_staging_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = write_weights(tmp_path, tiny_state())
    target = tmp_path / "converted" / "snapshot"

    def refuse(_self: Path, _target: Path) -> Path:
        message = "no rename"
        raise OSError(message)

    monkeypatch.setattr(Path, "rename", refuse)
    with pytest.raises(ModelSnapshotError, match="cannot move"):
        PickleWeightsConverter.convert(weights, sha256_of(weights), config_dir(tmp_path), target)
    assert list((tmp_path / "converted").iterdir()) == []


def test_the_staging_directory_is_made_beside_the_target_and_gone_after_the_rename(
    tmp_path: Path,
) -> None:
    weights = write_weights(tmp_path, tiny_state())
    target = tmp_path / "converted" / "snapshot"
    PickleWeightsConverter.convert(weights, sha256_of(weights), config_dir(tmp_path), target)
    assert [path.name for path in (tmp_path / "converted").iterdir()] == ["snapshot"]
