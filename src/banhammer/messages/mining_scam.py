"""The scam-domain lists (MIT licensed): a confirmed list and a list of suspicious domains (D44)."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from banhammer.messages.checksum import require_checksum
from banhammer.messages.constants import DOMAIN_PATTERN, SCAM_DOMAINS_KEY
from banhammer.messages.errors import MiningError
from banhammer.messages.mining_settings import PinnedFile, ScamSettings
from banhammer.messages.text_cleaning import fold_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScamDomains:
    """The domains of the two lists: the confirmed ones and the merely suspicious ones."""

    confirmed: frozenset[str]
    suspicious: frozenset[str]

    def __len__(self) -> int:
        """The number of domains of both lists."""
        return len(self.confirmed | self.suspicious)


class ScamDomainLoader:
    """Reads the JSON lists, each `{"domains": [...]}`, into sets of lowercase domains."""

    def __init__(self, settings: ScamSettings) -> None:
        """Read the lists of `settings`, each checked against its pinned sha256."""
        self._settings = settings

    def load(self) -> ScamDomains:
        """The domains of both lists, lowercase; a suspicious domain also confirmed stays confirmed.

        Raises:
            MiningError: A list is missing, differs from its pinned sha256, is not an object with
                a `domains` list of strings, or holds no domain at all; the message gives counts,
                never the entries.

        Each entry is folded as the messages are (`fold_text`), so an accented or fullwidth host
        becomes the ASCII host a folded message would yield. An entry that is still not a bare
        ASCII domain after folding (a short link with a path such as `bit.ly/...`, a host in
        another script, a word with no dot) is skipped and counted: the host pattern that reads
        the folded messages extracts bare ASCII hosts only, so it could never match.
        """
        confirmed = self._read(self._settings.confirmed)
        suspicious = self._read(self._settings.suspicious) - confirmed
        return ScamDomains(confirmed, suspicious)

    @staticmethod
    def _read(pinned: PinnedFile) -> frozenset[str]:
        require_checksum(pinned.path, pinned.sha256)
        entries = _entries(pinned.path)
        entered = {fold_text(entry.strip()) for entry in entries}
        domains = frozenset(entry for entry in entered if DOMAIN_PATTERN.fullmatch(entry))
        if not domains:
            message = f"{pinned.path}: none of {len(entries)} entries is a domain"
            raise MiningError(message)
        logger.info(
            "scam list %s: %d domains, %d entries skipped (a path, a non-ASCII host or no dot)",
            pinned.path.name,
            len(domains),
            len(entered) - len(domains),
        )
        return domains


def _entries(path: Path) -> list[str]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        message = f"{path}: the scam list cannot be read ({type(error).__name__})"
        raise MiningError(message) from None
    entries = content.get(SCAM_DOMAINS_KEY) if isinstance(content, dict) else None
    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        message = f"{path}: a scam list is an object with a '{SCAM_DOMAINS_KEY}' list of strings"
        raise MiningError(message)
    return entries
