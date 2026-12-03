import json
from pathlib import Path

from banhammer.core.seeding import Seeder
from banhammer.evaluation import (
    POWER_METRICS_FILE_NAME,
    POWER_REPORT_FILE_NAME,
    Claim,
    PowerAnalysis,
    PowerReport,
    PowerStage,
)
from evaluation_power import power_settings, simulator


def run_stage(directory: Path) -> PowerReport:
    settings = power_settings().model_copy(update={"n_simulations": 12, "n_bootstrap": 20})
    analysis = PowerAnalysis(
        settings, simulator(settings), Seeder(settings.seed), channel_level=True
    )
    return PowerStage(analysis, directory).run()


def test_the_stage_writes_the_report_and_the_metrics_into_a_new_directory(tmp_path: Path) -> None:
    directory = tmp_path / "new" / "power"
    report = run_stage(directory)
    assert (
        PowerReport.model_validate_json(
            (directory / POWER_REPORT_FILE_NAME).read_text(encoding="utf-8")
        )
        == report
    )


def test_the_metrics_hold_the_base_power_of_every_claim_and_the_lowest(tmp_path: Path) -> None:
    report = run_stage(tmp_path)
    metrics = json.loads((tmp_path / POWER_METRICS_FILE_NAME).read_text(encoding="utf-8"))
    powers = {item.claim.value: item.power for item in report.base.claims}
    assert metrics["base_power"] == powers
    assert set(metrics["base_power"]) == {claim.value for claim in Claim}
    assert metrics["lowest_base_power"] == min(powers.values())
    assert metrics["base_n_pairs"] == power_settings().design.n_pairs


def test_a_rerun_with_the_same_seed_writes_the_same_files(tmp_path: Path) -> None:
    run_stage(tmp_path / "first")
    run_stage(tmp_path / "second")
    for name in (POWER_REPORT_FILE_NAME, POWER_METRICS_FILE_NAME):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_dvclive_writes_only_its_summary_beside_the_report(tmp_path: Path) -> None:
    run_stage(tmp_path)
    assert sorted(path.name for path in tmp_path.rglob("*")) == sorted(
        [POWER_METRICS_FILE_NAME, POWER_REPORT_FILE_NAME]
    )
