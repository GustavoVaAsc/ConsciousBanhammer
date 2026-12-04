"""The scam-domain lists (MIT licensed): a confirmed list and a list of suspicious domains (D44)."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from banhammer.messages.checksum import require_checksum
from banhammer.messages.constants import DOMAIN_PATTERN, SCAM_DOMAINS_KEY
from banhammer.messages.errors import MiningError
from banhammer.messages.mining_settings import PinnedFile, ScamSettings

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
                a `domains` list of strings, or holds an entry that is not a domain; the message
                gives counts, never the entries.
        """
        confirmed = self._read(self._settings.confirmed)
        suspicious = self._read(self._settings.suspicious) - confirmed
        return ScamDomains(confirmed, suspicious)

    @staticmethod
    def _read(pinned: PinnedFile) -> frozenset[str]:
        require_checksum(pinned.path, pinned.sha256)
        entries = _entries(pinned.path)
        domains = {entry.strip().lower() for entry in entries}
        invalid = sum(1 for domain in domains if not DOMAIN_PATTERN.fullmatch(domain))
        if invalid:
            message = f"{pinned.path}: {invalid} of {len(entries)} entries are not domains"
            raise MiningError(message)
        logger.info("scam list %s: %d domains", pinned.path.name, len(domains))
        return frozenset(domains)


def _entries(path: Path) -> list[str]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        message = f"{path}: the scam list cannot be read ({type(error).__name__})"
        raise MiningError(message) from error
    entries = content.get(SCAM_DOMAINS_KEY) if isinstance(content, dict) else None
    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        message = f"{path}: a scam list is an object with a '{SCAM_DOMAINS_KEY}' list of strings"
        raise MiningError(message)
    return entries
