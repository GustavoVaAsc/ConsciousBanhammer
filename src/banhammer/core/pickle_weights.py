"""The one place that reads a pickle checkpoint: a hash-checked conversion to safetensors (H16).

A few encoders of D26 publish only `pytorch_model.bin`. The rest of the project never reads a
pickle (`verify_snapshot` refuses one). `PickleWeightsConverter` makes the single exception, under
narrow conditions: the model and its commit are in `PICKLE_ONLY_WEIGHTS`, the file has the sha256
recorded there, `torch.load(weights_only=True)` accepts it and it is a flat dict of tensors. Its
tensors are written to a local safetensors snapshot, which the model is then loaded from.
"""

import hashlib
import hmac
import json
import pickle
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import BinaryIO

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HFValidationError
from safetensors.torch import save_file

from banhammer.core.constants import (
    CONVERSION_MANIFEST_FILE_NAME,
    HASH_CHUNK_BYTES,
    PICKLE_ONLY_WEIGHTS,
    PICKLE_WEIGHTS_FILE_NAME,
    PRIVATE_DIRECTORY_MODE,
    SAFETENSORS_WEIGHTS_FILE_NAME,
    STAGING_DIRECTORY_INFIX,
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
from banhammer.core.model_snapshot import download_snapshot, verify_snapshot

SAFETENSORS_METADATA = {"format": "pt"}


def fetch_pickle_file(model: str, revision: str, staging: Path) -> Path:
    """Download `pytorch_model.bin` of `model` at commit `revision` into `staging`.

    Only that one file name is ever requested. Nothing reads the file here.

    Raises:
        ModelSnapshotError: The model id is malformed or the download fails.
    """
    try:
        return Path(
            hf_hub_download(
                repo_id=model,
                filename=PICKLE_WEIGHTS_FILE_NAME,
                revision=revision,
                local_dir=staging,
            )
        )
    except (OSError, HFValidationError) as error:
        message = f"cannot download {PICKLE_WEIGHTS_FILE_NAME} of {model} at {revision}: {error}"
        raise ModelSnapshotError(message) from error


class PickleWeightsConverter:
    """Turns the pickle weights of a listed model into a local safetensors snapshot.

    `prepare` is the whole path: check the pin, download the config and tokenizer files through
    `download_snapshot` (which fetches no weights for such a repository), download the one pickle
    file to a temporary directory, and `convert` it into
    `<destination>/<model with / as -->/<revision>`. A snapshot already converted is reused. The
    callables that download are injected, so the tests use none. `trust_remote_code` is never
    involved: nothing here imports model code.
    """

    def __init__(
        self,
        destination: Path,
        pins: Mapping[str, PickleWeightsPin] = PICKLE_ONLY_WEIGHTS,
        fetch_config: Callable[[str, str], Path] = download_snapshot,
        fetch_weights: Callable[[str, str, Path], Path] = fetch_pickle_file,
    ) -> None:
        """Take the directory for converted snapshots, the pins and the two downloads."""
        self._destination = destination
        self._pins = pins
        self._fetch_config = fetch_config
        self._fetch_weights = fetch_weights

    def handles(self, model: str) -> bool:
        """Whether `model` is one whose weights come from a pickle."""
        return model in self._pins

    def prepare(self, model: str, revision: str) -> Path:
        """The local safetensors snapshot of `model` at `revision`, converted if needed.

        A snapshot converted earlier is re-checked against its manifest on every use.

        Raises:
            UnrecordedWeightsHashError: The sha256 of the model's file is not recorded.
            ModelSnapshotError: The model is not listed, the revision is not the pinned one, a
                download fails, or the converted directory cannot be put in place.
            WeightsHashMismatchError: The downloaded file is not the one recorded.
            InvalidPickleWeightsError: The file is not a flat dict of tensors.
            ConvertedSnapshotError: An earlier conversion no longer matches its manifest or the
                pin.
        """
        pin = self._pin(model, revision)
        target = self._destination / model.replace("/", "--") / revision
        if target.exists():
            self._check_converted(target, pin)
            return target
        config = self._fetch_config(model, revision)
        with TemporaryDirectory() as downloads:
            weights = self._fetch_weights(model, revision, Path(downloads))
            self.convert(weights, pin.sha256, config, target)
        return target

    @classmethod
    def convert(
        cls, weights_file: Path, expected_sha256: str, config_dir: Path, target: Path
    ) -> None:
        """Check the hash of `weights_file`, read it and write the snapshot `target`.

        The file is opened once: it is hashed from the stream, and only if the hash matches is
        the same stream read as a pickle. `target` appears only when complete: it is built in a
        temporary directory beside it and renamed. `config_dir` must pass `verify_snapshot`. The
        snapshot holds the config files, `model.safetensors` and `conversion.json`, which
        records the source sha256 and the sha256 of every other file.

        Raises:
            WeightsHashMismatchError: The sha256 of `weights_file` is not `expected_sha256`.
            InvalidPickleWeightsError: The file is not a flat dict of tensors.
            ModelSnapshotError: `config_dir` holds a file outside the allowed patterns, or the
                finished snapshot cannot be moved to `target`.
        """
        verify_snapshot(config_dir)
        tensors = cls._read_tensors(weights_file, expected_sha256)
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(dir=target.parent, prefix=target.name + STAGING_DIRECTORY_INFIX))
        try:
            cls._write_snapshot(staging, tensors, config_dir, expected_sha256)
            try:
                staging.rename(target)
            except OSError as error:
                message = f"cannot move the converted snapshot to {target}: {error}"
                raise ModelSnapshotError(message) from error
        except Exception:
            shutil.rmtree(staging)
            raise

    def _pin(self, model: str, revision: str) -> PickleWeightsPin:
        if model not in self._pins:
            message = f"{model} is not listed as a model whose weights come from a pickle"
            raise ModelSnapshotError(message)
        pin = self._pins[model]
        if revision != pin.revision:
            message = (
                f"revision {revision} of {model} is not the recorded one ({pin.revision}); "
                "record the sha256 of the new revision first"
            )
            raise ModelSnapshotError(message)
        if pin.sha256 == UNRECORDED_SHA256:
            message = (
                f"the sha256 of {PICKLE_WEIGHTS_FILE_NAME} of {model} at {revision} is not "
                "recorded in banhammer.core.constants.PICKLE_ONLY_WEIGHTS"
            )
            raise UnrecordedWeightsHashError(message)
        return pin

    @staticmethod
    def _read_tensors(path: Path, expected: str) -> dict[str, torch.Tensor]:
        with path.open("rb") as stream:
            digest = _stream_sha256(stream)
            if not hmac.compare_digest(digest, expected):
                message = f"{path.name} has sha256 {digest}, expected {expected}"
                raise WeightsHashMismatchError(message)
            stream.seek(0)
            try:
                loaded = torch.load(stream, weights_only=True, map_location="cpu")
            except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError, OSError) as error:
                message = f"{path.name} cannot be read with weights_only loading: {error}"
                raise InvalidPickleWeightsError(message) from error
        if not isinstance(loaded, dict) or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in loaded.items()
        ):
            message = f"{path.name} is not a flat dict of tensors"
            raise InvalidPickleWeightsError(message)
        return {key: value.detach().contiguous().clone() for key, value in loaded.items()}

    @staticmethod
    def _write_snapshot(
        staging: Path, tensors: dict[str, torch.Tensor], config_dir: Path, source_sha256: str
    ) -> None:
        shutil.copytree(config_dir, staging, dirs_exist_ok=True)
        staging.chmod(PRIVATE_DIRECTORY_MODE)
        save_file(tensors, staging / SAFETENSORS_WEIGHTS_FILE_NAME, metadata=SAFETENSORS_METADATA)
        manifest = {"source_sha256": source_sha256, "files": _file_hashes(staging)}
        (staging / CONVERSION_MANIFEST_FILE_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify_snapshot(staging)

    @staticmethod
    def _check_converted(target: Path, pin: PickleWeightsPin) -> None:
        verify_snapshot(target)
        manifest_path = target / CONVERSION_MANIFEST_FILE_NAME
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            recorded_source = manifest["source_sha256"]
            recorded_files = manifest["files"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            message = f"{target} has no readable {CONVERSION_MANIFEST_FILE_NAME}: {error}"
            raise ConvertedSnapshotError(message) from error
        if recorded_source != pin.sha256:
            message = f"{target} was converted from a file other than the recorded {pin.sha256}"
            raise ConvertedSnapshotError(message)
        if recorded_files != _file_hashes(target):
            message = f"the files of {target} differ from {CONVERSION_MANIFEST_FILE_NAME}"
            raise ConvertedSnapshotError(message)


def _stream_sha256(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _file_hashes(directory: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path != directory / CONVERSION_MANIFEST_FILE_NAME:
            with path.open("rb") as stream:
                hashes[path.relative_to(directory).as_posix()] = _stream_sha256(stream)
    return hashes
