"""Reads the item file of the annotation app: one `PilotItem` per JSON line.

Functional module: one stateless read-and-check function over a file.
"""

from pathlib import Path

from pydantic import ValidationError

from banhammer.annotation.errors import ItemFileError
from banhammer.labeling import PilotItem


def read_items(path: Path) -> tuple[PilotItem, ...]:
    """The items of the file in file order, read in place (the file is never copied, H14).

    Raises:
        ItemFileError: The file cannot be read, a line is not valid UTF-8 or not a `PilotItem`,
            a pair id repeats, an item repeats a rule id, or the file is empty. Messages carry
            line numbers and counts, never text.
    """
    try:
        lines = path.read_bytes().split(b"\n")
    except OSError as error:
        message = f"{path}: the item file cannot be read ({type(error).__name__})"
        raise ItemFileError(message) from None
    items = tuple(
        _parse(path, number, line) for number, line in enumerate(lines, start=1) if line.strip()
    )
    _require_consistent(path, items)
    return items


def _parse(path: Path, number: int, line: bytes) -> PilotItem:
    try:
        return PilotItem.model_validate_json(line.decode("utf-8"))
    except UnicodeDecodeError:
        message = f"{path}: line {number} is not valid UTF-8"
        raise ItemFileError(message) from None
    except ValidationError as error:
        message = f"{path}: line {number} is not a pilot item ({error.error_count()} errors)"
        raise ItemFileError(message) from None


def _require_consistent(path: Path, items: tuple[PilotItem, ...]) -> None:
    if not items:
        message = f"{path}: the item file has no items"
        raise ItemFileError(message)
    ids = [item.pair_id for item in items]
    if len(set(ids)) != len(ids):
        message = f"{path}: pair ids repeat ({len(ids) - len(set(ids))} duplicates)"
        raise ItemFileError(message)
    repeating = [item.pair_id for item in items if _repeats_a_rule_id(item)]
    if repeating:
        message = f"{path}: {len(repeating)} items repeat a rule id"
        raise ItemFileError(message)


def _repeats_a_rule_id(item: PilotItem) -> bool:
    rule_ids = [rule.rule_id for rule in item.rules]
    return len(set(rule_ids)) != len(rule_ids)
