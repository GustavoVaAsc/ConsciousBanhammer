"""What the DVC stage `power_simulation` does: run the analysis and write its two files."""

import logging
from pathlib import Path

from dvclive.live import Live

from banhammer.core.atomic_write import atomic_destination
from banhammer.evaluation.constants import POWER_REPORT_FILE_NAME
from banhammer.evaluation.power_analysis import PowerAnalysis
from banhammer.evaluation.power_records import PowerReport

logger = logging.getLogger(__name__)

BASE_POWER_KEY = "base_power"
BASE_PAIRS_KEY = "base_n_pairs"
LOWEST_BASE_POWER_KEY = "lowest_base_power"


class PowerStage:
    """Runs a `PowerAnalysis` and writes the report and a DVCLive metrics file to a directory.

    The report is the whole `PowerReport` as JSON. The metrics go through DVCLive (D5), which
    writes them to `metrics.json` in the same directory: the power of each claim at the base
    design, the lowest of them, and the ordinary pairs of the base design. Only the summary is
    written, with no plots, no `dvc.yaml` and no experiment, because `dvc.yaml` of the pipeline
    declares the file and `dvc exp run` saves the experiment.
    """

    def __init__(self, analysis: PowerAnalysis, directory: Path) -> None:
        """Take the analysis to run and the directory to write into; it is created on `run`."""
        self._analysis = analysis
        self._directory = directory

    def run(self) -> PowerReport:
        """Simulate, write `power_report.json` and the DVCLive metrics, and return the report."""
        report = self._analysis.run()
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._directory / POWER_REPORT_FILE_NAME) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        logger.info("wrote %s", POWER_REPORT_FILE_NAME)
        self._log_metrics(report)
        return report

    def _log_metrics(self, report: PowerReport) -> None:
        powers = {item.claim.value: item.power for item in report.base.claims}
        with Live(str(self._directory), save_dvc_exp=False, dvcyaml=False) as live:
            for claim, power in powers.items():
                live.log_metric(f"{BASE_POWER_KEY}/{claim}", power, plot=False)
            live.log_metric(LOWEST_BASE_POWER_KEY, min(powers.values()), plot=False)
            live.log_metric(BASE_PAIRS_KEY, report.base.n_pairs, plot=False)
