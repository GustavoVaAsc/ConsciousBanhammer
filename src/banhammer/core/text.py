"""Short, safe descriptions of untrusted values for error messages (H12).

Functional module: stateless text helpers.

A value read from a hand-written file or an external source can be huge or nested, and an
error message that repeats it can be huge too: a YAML alias bomb makes `repr` of a small file
expand without bound. These helpers show at most `CLIP_LIMIT` characters of a string and only
the type name of anything else.
"""

from collections.abc import Iterable

from banhammer.core.constants import CLIP_ITEMS, CLIP_LIMIT


def clip(value: object) -> str:
    """The quoted start of a string (up to `CLIP_LIMIT` characters), or the type name otherwise."""
    if not isinstance(value, str):
        return type(value).__name__
    marker = "..." if len(value) > CLIP_LIMIT else ""
    return repr(value[:CLIP_LIMIT]) + marker


def clip_all(values: Iterable[object]) -> str:
    """The first `CLIP_ITEMS` values, each clipped, and how many more there are."""
    items = list(values)
    shown = ", ".join(clip(value) for value in items[:CLIP_ITEMS])
    rest = len(items) - CLIP_ITEMS
    return f"{shown}, and {rest} more" if rest > 0 else shown
