"""Download of named files of the source dataset at its pinned commit.

Functional module: one stateless wrapper around the hub download.
"""

import os
import re
from collections.abc import Sequence
from pathlib import Path
from time import monotonic

from huggingface_hub import constants as hub_constants
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HFValidationError

from banhammer.messages.constants import FILE_NAME_PATTERN, XET_DISABLE_VARIABLE
from banhammer.messages.errors import SourceDownloadError
from banhammer.messages.settings import SourceSettings


def disable_xet() -> None:
    """Make `huggingface_hub` download over plain HTTP in this process.

    The dataset is Xet-backed, and the Xet client (`hf_xet`) keeps a persistent chunk cache of
    every file under `HF_XET_CACHE` (by default `~/.cache/huggingface/xet`), outside the
    directories the pipeline declares, and its transfer is not bounded by the per-read
    `HF_HUB_DOWNLOAD_TIMEOUT`. `huggingface_hub` reads `HF_HUB_DISABLE_XET` into
    `constants.HF_HUB_DISABLE_XET` at import, and checks that constant, not the environment, each
    time it downloads. So this sets the constant, which works whatever was imported before, and
    the variable, for anything that reads the environment. `download_source` refuses to run until
    it has been called.
    """
    os.environ[XET_DISABLE_VARIABLE] = "1"
    hub_constants.HF_HUB_DISABLE_XET = True


def download_source(
    source: SourceSettings, target: Path, file_names: Sequence[str], deadline: float
) -> list[Path]:
    """Fetch the files named `file_names` of `source` at its pinned commit, one after the other.

    The files go into `target / <revision>`, so files of another revision never mix in, and
    other files already in that directory (from an earlier selection) are left alone and not
    returned. The commit hash is validated by `SourceSettings`, so a branch or a tag cannot reach
    the hub. Each name must be a plain file name (letters, digits, `_`, `.` and `-`, not starting
    with a dot): no path, no pattern. Besides the files, the library writes only its own
    `.cache/huggingface` metadata and lock files inside that directory.

    The files are fetched one at a time with `hf_hub_download`, in this thread, so no worker is
    ever left running after a failure, and over plain HTTP (`disable_xet` must have been called).
    Each request is then bounded by the library: the metadata request by `etag_timeout`, each
    read of the transfer by the hub's own `HF_HUB_DOWNLOAD_TIMEOUT`, which `huggingface_hub`
    reads at import and which defaults to 10 seconds (`hf_hub_download` has no parameter for it).
    `deadline` is an absolute `time.monotonic()` value, shared by every download of a run and
    checked before each file, so a download can overrun it by at most one file's transfer. A tree
    listing, the one call the library leaves without a timeout, is not made here: the caller
    supplies the names.

    Returns:
        The paths of the files, in the order of `file_names`.

    Raises:
        SourceDownloadError: Xet downloads are still enabled, a name is invalid or the list is
            empty, the repository, revision or file does not exist, a request fails, the
            deadline passes before every file is done, the hub returns a path other than the
            expected one, or the directory holds a symlink (also a dangling one), which is never
            followed. The message names the exception class and counts, never the hub's text or
            a file name.
    """
    if not hub_constants.HF_HUB_DISABLE_XET:
        message = "Xet downloads are enabled: call disable_xet() before downloading"
        raise SourceDownloadError(message)
    invalid = [name for name in file_names if not re.fullmatch(FILE_NAME_PATTERN, name)]
    if invalid or not file_names:
        message = f"{len(invalid)} invalid file name(s) among {len(file_names)} requested"
        raise SourceDownloadError(message)
    directory = target / source.revision
    _reject_links(source, directory)
    paths: list[Path] = []
    for name in file_names:
        if monotonic() >= deadline:
            message = (
                f"the download of {source.repo_id} passed its deadline: "
                f"{len(paths)} of {len(file_names)} file(s) done"
            )
            raise SourceDownloadError(message)
        paths.append(_download_file(source, directory, name))
    _reject_links(source, directory)
    return paths


def _download_file(source: SourceSettings, directory: Path, name: str) -> Path:
    try:
        fetched = hf_hub_download(
            repo_id=source.repo_id,
            repo_type="dataset",
            revision=source.revision,
            filename=name,
            local_dir=directory,
            etag_timeout=source.etag_timeout,
        )
    except (OSError, HFValidationError) as error:
        message = (
            f"cannot download {source.repo_id} at revision {source.revision}: "
            f"{type(error).__name__}"
        )
        raise SourceDownloadError(message) from error
    expected = directory / name
    if not isinstance(fetched, str) or Path(fetched).resolve() != expected.resolve():
        message = f"{source.repo_id} at {source.revision}: the hub returned an unexpected path"
        raise SourceDownloadError(message)
    return expected


def _reject_links(source: SourceSettings, directory: Path) -> None:
    if not directory.is_symlink() and not directory.exists():
        return
    entries = [directory, *directory.rglob("*")]
    links = [path for path in entries if path.is_symlink()]
    if links:
        message = f"{source.repo_id} at {source.revision}: {len(links)} symlink(s) are not allowed"
        raise SourceDownloadError(message)
