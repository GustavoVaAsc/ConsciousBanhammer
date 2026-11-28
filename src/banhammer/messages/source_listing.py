"""Sizes of the files of the source dataset at its pinned commit.

Functional module: one stateless wrapper around the hub listing.
"""

from huggingface_hub import HfApi, RepoFile
from huggingface_hub.errors import HFValidationError

from banhammer.messages.errors import SourceDownloadError
from banhammer.messages.hub_deadline import call_within
from banhammer.messages.settings import SourceSettings


def list_file_sizes(source: SourceSettings) -> dict[str, int]:
    """The size in bytes of every file at the top level of `source` at its pinned commit.

    Selection needs the sizes before anything is downloaded, and the server index does not hold
    them. The hub client sends the paged listing with no timeout (`list_repo_tree` has no
    parameter for one), so the whole listing runs under `source.listing_timeout`
    (`hub_deadline`). After a timeout the listing thread may still be running, which is harmless
    (it only reads), but the caller must end the process after the error.

    Raises:
        SourceDownloadError: The repository or revision does not exist, the listing fails, or it
            does not finish in time. The message names the exception class, never the hub's text.
    """

    def list_sizes() -> dict[str, int]:
        tree = HfApi().list_repo_tree(source.repo_id, repo_type="dataset", revision=source.revision)
        return {entry.path: entry.size for entry in tree if isinstance(entry, RepoFile)}

    try:
        return call_within(source.listing_timeout, list_sizes, "the file listing")
    except (OSError, HFValidationError) as error:
        message = (
            f"cannot list {source.repo_id} at revision {source.revision}: {type(error).__name__}"
        )
        raise SourceDownloadError(message) from error
