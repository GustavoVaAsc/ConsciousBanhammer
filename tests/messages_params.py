from pathlib import Path

import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.messages import MESSAGES_SECTION, BuildSettings, MessagesSettings

REPO_ROOT = Path(__file__).resolve().parent.parent
UNPINNED = "0" * 40
PINNED = "ab" * 20
REPOSITORY_REVISION = "045d40ae230d5b6f8f93dcc54b02c97d839adf1d"  # pragma: allowlist secret


def repository_document() -> dict[str, dict[str, object]]:
    document: dict[str, dict[str, object]] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    return document


def pinned_section() -> dict[str, object]:
    """The `messages` section of the repository params."""
    return repository_document()[MESSAGES_SECTION]


def messages_settings() -> MessagesSettings:
    return MessagesSettings.model_validate(pinned_section())


def build_settings() -> BuildSettings:
    return BuildSettings.model_validate(pinned_section())
