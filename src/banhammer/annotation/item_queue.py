"""The order in which items are shown: the unlabelled ones, and a cursor over the labelled ones."""

from bisect import insort
from collections.abc import Mapping, Sequence

from banhammer.annotation.errors import LabelFileMismatchError
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import PilotItem


class ItemQueue:
    """Walks the items in file order, skipping those that already have a record in force.

    The labelled items form a history in item-file order: a new record is inserted at the item's
    file position, and a correction never moves an item within it. The current item is the first
    item without a record, unless the cursor is on the history. `go_back` moves the cursor one
    item earlier each call (a "can't judge" item is in the history too), `keep_as_is` moves it
    one item later without a new record, and saving a record there replaces the record in force
    and moves it one later. Past the last history entry the cursor is off the history and the
    walk is at the first unlabelled item.
    """

    def __init__(
        self, items: Sequence[PilotItem], resolved: Mapping[str, HumanVerdictLabel]
    ) -> None:
        """Take the items and the records in force.

        Raises:
            LabelFileMismatchError: A record is for a pair id that is not among the items.
        """
        self._items = {item.pair_id: item for item in items}
        unknown = [pair_id for pair_id in resolved if pair_id not in self._items]
        if unknown:
            message = f"{len(unknown)} labelled pair ids are not in the item file"
            raise LabelFileMismatchError(message)
        self._position = {pair_id: index for index, pair_id in enumerate(self._items)}
        self._labels = dict(resolved)
        self._history = [pair_id for pair_id in self._items if pair_id in self._labels]
        self._cursor: int | None = None

    @property
    def total(self) -> int:
        """The number of items."""
        return len(self._items)

    @property
    def labelled(self) -> int:
        """The number of items with a record in force."""
        return len(self._labels)

    @property
    def current(self) -> PilotItem | None:
        """The item to show, or `None` when every item has a record and the cursor is off."""
        if self._cursor is not None:
            return self._items[self._history[self._cursor]]
        return next(
            (item for item in self._items.values() if item.pair_id not in self._labels), None
        )

    @property
    def current_label(self) -> HumanVerdictLabel | None:
        """The record in force of the current item: set only while it is reopened."""
        item = self.current
        return None if item is None else self._labels.get(item.pair_id)

    @property
    def can_go_back(self) -> bool:
        """Whether an earlier labelled item can be reopened."""
        return bool(self._history) and self._cursor != 0

    def go_back(self) -> None:
        """Reopen the labelled item before the current one."""
        if not self.can_go_back:
            return
        self._cursor = len(self._history) - 1 if self._cursor is None else self._cursor - 1

    def keep_as_is(self) -> bool:
        """Leave the reopened item with the record in force and move one item later.

        Returns whether an item was reopened, so there was something to keep.
        """
        if self._cursor is None:
            return False
        following = self._cursor + 1
        self._cursor = following if following < len(self._history) else None
        return True

    def record(self, label: HumanVerdictLabel) -> None:
        """Put `label` in force for the current item and move on."""
        item = self.current
        if item is None or item.pair_id != label.pair_id:
            message = "the label is not for the current item"
            raise LabelFileMismatchError(message)
        reopened = self._cursor is not None
        self._labels[label.pair_id] = label
        if reopened:
            self.keep_as_is()
        else:
            insort(self._history, label.pair_id, key=self._position.__getitem__)
