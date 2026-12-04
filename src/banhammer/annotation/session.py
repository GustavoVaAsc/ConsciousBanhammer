"""One labelling session: the queue, the builder and the log, with no web framework in sight."""

import logging
import threading

from banhammer.annotation.errors import StaleItemError
from banhammer.annotation.item_queue import ItemQueue
from banhammer.annotation.item_view import ItemView, render_item
from banhammer.annotation.label_form import LabelBuilder, LabelForm
from banhammer.annotation.label_log import LabelLog
from banhammer.labeling import PilotItem

logger = logging.getLogger(__name__)


class AnnotationSession:
    """Shows the current item, saves a validated label and walks back over the labelled items.

    One lock serialises the three actions, so two requests never interleave the check of the
    shown id, the write and the move. Every action takes the pair id the page showed
    (`shown_id`, empty when it showed the finished screen) and refuses with `StaleItemError`
    when the current item is another one, so a page that is out of date (another tab, a reload
    after a restart) can never save a label onto the wrong item.
    """

    def __init__(self, queue: ItemQueue, builder: LabelBuilder, log: LabelLog) -> None:
        """Take the collaborators; nothing is read or written here."""
        self._queue = queue
        self._builder = builder
        self._log = log
        self._lock = threading.Lock()

    @property
    def view(self) -> ItemView | None:
        """The current item as the screen shows it, or `None` when there is none."""
        item = self._queue.current
        if item is None:
            return None
        return render_item(item, self._queue.current_label)

    @property
    def progress(self) -> tuple[int, int]:
        """Items with a record in force, and items in all."""
        return self._queue.labelled, self._queue.total

    @property
    def can_go_back(self) -> bool:
        """Whether a labelled item can be reopened."""
        return self._queue.can_go_back

    def submit(self, form: LabelForm, shown_id: str) -> None:
        """Validate `form` for the current item, append the record, and move on.

        Raises:
            StaleItemError: The page showed another item; nothing is written.
            InvalidLabelFormError: The form cannot be saved; nothing is written.
            LabelWriteError: The file cannot be written; the walk does not move.
        """
        with self._lock:
            item = self._require_shown(shown_id)
            if item is None:
                return
            label = self._builder.build(item, form)
            self._log.append(label)
            self._queue.record(label)
            logger.info(
                "saved label of %s (skipped=%s), %d of %d items have a record",
                item.pair_id,
                label.skipped,
                self._queue.labelled,
                self._queue.total,
            )

    def go_back(self, shown_id: str) -> None:
        """Reopen the labelled item before the current one; saving it supersedes its record."""
        with self._lock:
            self._require_shown(shown_id)
            self._queue.go_back()

    def keep_as_is(self, shown_id: str) -> bool:
        """Leave a reopened item as it is, with no new record, and move one item later.

        Returns whether a reopened item was kept; at the frontier there is nothing to keep.
        """
        with self._lock:
            self._require_shown(shown_id)
            return self._queue.keep_as_is()

    def _require_shown(self, shown_id: str) -> PilotItem | None:
        item = self._queue.current
        current_id = "" if item is None else item.pair_id
        if shown_id != current_id:
            message = "The page was out of date and has been reloaded; nothing was saved."
            raise StaleItemError(message)
        return item
