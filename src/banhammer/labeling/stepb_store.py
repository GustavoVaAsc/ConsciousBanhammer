"""Writes the report of a Step-B run, named after its hosted model, provider and scope."""

import re
from pathlib import Path

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import (
    MODEL_FILE_NAME_UNSAFE,
    STEPB_FULL_SCOPE,
    STEPB_REPORT_TEMPLATE,
    STEPB_SMOKE_SCOPE_TEMPLATE,
)
from banhammer.labeling.stepb_records import StepBReport


class StepBStore:
    """The directory of the Step-B reports, one JSON file per model, provider, prompt and scope.

    The name carries the model id and the provider (with the characters a file name should not
    have turned into `-`), the prompt hash and the scope (`all`, or `first<N>` for a smoke test
    of N pairs), so the candidates of a comparison sit side by side, a smoke test never replaces
    a full report, and a rerun replaces only its own. A report is written atomically.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    def report_path(
        self, model: str, provider: str, prompt_hash: str, pair_limit: int | None
    ) -> Path:
        """Where the report of `model` through `provider` under `prompt_hash` is."""
        name = STEPB_REPORT_TEMPLATE.format(
            model=re.sub(MODEL_FILE_NAME_UNSAFE, "-", model),
            provider=re.sub(MODEL_FILE_NAME_UNSAFE, "-", provider),
            prompt_hash=prompt_hash,
            scope=STEPB_FULL_SCOPE
            if pair_limit is None
            else STEPB_SMOKE_SCOPE_TEMPLATE.format(limit=pair_limit),
        )
        return self._directory / name

    def write_report(self, report: StepBReport) -> Path:
        """Write `report` as JSON and return the path."""
        path = self.report_path(
            report.model, report.provider, report.prompt_hash, report.pair_limit
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_destination(path) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path
