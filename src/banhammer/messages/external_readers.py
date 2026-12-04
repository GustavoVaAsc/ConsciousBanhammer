"""The readers of the file formats of the external sets, each into a lazy frame of strings.

Functional module: stateless readers, chosen by file suffix.

Every reader gives all columns as strings (`infer_schema=False` or the like), so a malformed
cell cannot fail a read; the adapter casts, and counts what does not cast.
"""

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import MappingProxyType

import polars as pl

from banhammer.messages.constants import HATERNET_COLUMNS, HATERNET_SEPARATOR
from banhammer.messages.errors import ExternalSetError

TSV_SEPARATOR = "\t"


def read_separated_lines(path: Path) -> pl.LazyFrame:
    """A text file of `id;||;text;||;label` lines (HaterNet), as the columns `id`, `text`, `label`.

    The id is cut at the first separator and the label at the last, so a separator inside the
    text stays in the text.

    Raises:
        ExternalSetError: A line lacks the separators; the message gives line numbers only.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [_split_line(line) for line in lines]
    broken = [number for number, row in enumerate(rows, start=1) if row is None]
    if broken:
        message = f"{path.name}: lines {broken[:10]} do not hold the three fields"
        raise ExternalSetError(message)
    kept = [row for row in rows if row is not None]
    schema = dict.fromkeys(HATERNET_COLUMNS, pl.String)
    return pl.DataFrame(kept, schema=schema, orient="row").lazy()


def _split_line(line: str) -> tuple[str, str, str] | None:
    identifier, separator, rest = line.partition(HATERNET_SEPARATOR)
    text, last_separator, label = rest.rpartition(HATERNET_SEPARATOR)
    if not separator or not last_separator:
        return None
    return identifier, text, label


EXTERNAL_READERS: Mapping[str, Callable[[Path], pl.LazyFrame]] = MappingProxyType(
    {
        ".parquet": pl.scan_parquet,
        ".json": partial(pl.scan_ndjson, infer_schema_length=None),
        ".jsonl": partial(pl.scan_ndjson, infer_schema_length=None),
        ".ndjson": partial(pl.scan_ndjson, infer_schema_length=None),
        ".csv": partial(pl.scan_csv, infer_schema=False),
        ".tsv": partial(pl.scan_csv, separator=TSV_SEPARATOR, infer_schema=False),
        ".txt": read_separated_lines,
    }
)
