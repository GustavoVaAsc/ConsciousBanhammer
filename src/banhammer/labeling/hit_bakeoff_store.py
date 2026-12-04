"""Writes the report of a hit-detector bake-off, named after its variant and judge model."""

import re
from pathlib import Path

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import (
    HIT_BAKEOFF_REPORT_TEMPLATE,
    MODEL_FILE_NAME_UNSAFE,
    HitVariant,
)
from banhammer.labeling.hit_bakeoff_records import HitBakeoffReport


class HitBakeoffStore:
    """The directory of the bake-off reports, one JSON file per hit variant and judge model.

    The name carries the variant, the model id (with the characters a file name should not
    have turned into `-`) and the prompt hash, so the four runs of a bake-off, two variants on two
    models, sit side by side, a run after a change of the prompt does not replace the report of
    the earlier prompt, and a rerun of one replaces only its own report. A report is written
    atomically.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    def report_path(self, variant: HitVariant, model: str, prompt_hash: str) -> Path:
        """Where the report of `variant` on `model` under the prompt of `prompt_hash` is."""
        slug = re.sub(MODEL_FILE_NAME_UNSAFE, "-", model)
        name = HIT_BAKEOFF_REPORT_TEMPLATE.format(
            variant=variant.value, model=slug, prompt_hash=prompt_hash
        )
        return self._directory / name

    def write_report(self, report: HitBakeoffReport) -> Path:
        """Write `report` as JSON and return the path."""
        path = self.report_path(report.hit_variant, report.model, report.prompt_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_destination(path) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path
