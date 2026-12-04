"""Entry point of the labelling app, run as `python -m banhammer.annotation.label_app`.

Functional module: entry point of a command-line program, not a DVC stage.
"""

import logging
import secrets
import sys
from collections.abc import Sequence

from banhammer.annotation.arguments import AppArguments
from banhammer.annotation.constants import (
    AUTH_USERNAME,
    LOG_FORMAT,
    RULE_NUMBER_START,
    TOKEN_BYTES,
)
from banhammer.annotation.gradio_view import LabelPage
from banhammer.annotation.item_file import read_items
from banhammer.annotation.item_queue import ItemQueue
from banhammer.annotation.label_form import LabelBuilder
from banhammer.annotation.label_log import LabelLog
from banhammer.annotation.session import AnnotationSession
from banhammer.core.records import HumanLabelReader

logger = logging.getLogger(__name__)


def build_session(arguments: AppArguments) -> tuple[AnnotationSession, int]:
    """Wire a session from the items and the labels so far, with the largest rule count.

    The item file is read in place and never copied.
    """
    items = read_items(arguments.items)
    log = LabelLog(arguments.output, arguments.items)
    resolved = HumanLabelReader().read_resolved(arguments.output)
    queue = ItemQueue(items, resolved)
    logger.info("%d items, %d already have a record", queue.total, queue.labelled)
    session = AnnotationSession(queue, LabelBuilder(arguments.annotator), log)
    return session, max(len(item.rules) for item in items)


def announce_credentials(user: str, token: str) -> None:
    """Print the login once on the console; it is never logged and never written to disk."""
    sys.stdout.write(f"Login for this run: user '{user}', password '{token}'\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the arguments and serve the page on the loopback address until interrupted."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    arguments = AppArguments.parse(sys.argv[1:] if argv is None else argv)
    session, rule_count = build_session(arguments)
    credentials = (AUTH_USERNAME, secrets.token_urlsafe(TOKEN_BYTES))
    announce_credentials(*credentials)
    page = LabelPage(session, range(RULE_NUMBER_START, RULE_NUMBER_START + rule_count))
    page.serve(arguments.port, credentials)


if __name__ == "__main__":
    main()
