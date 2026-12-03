import numpy as np

from banhammer.core.seeding import Seeder
from banhammer.evaluation import (
    Claim,
    ClaimPower,
    PowerAnalysis,
    PowerReport,
    PowerSettings,
    StudyDesign,
    Sweep,
)
from evaluation_power import power_settings, simulator


class StubSimulator:
    """Gives every claim the power of the held-out rulesets over 10, and counts the designs."""

    def __init__(self) -> None:
        self.designs: list[StudyDesign] = []

    def simulate(self, design: StudyDesign, rng: np.random.Generator) -> tuple[ClaimPower, ...]:
        self.designs.append(design)
        power = min(design.heldout_rulesets / 10, 1.0)
        return tuple(
            ClaimPower(
                claim=claim,
                power=power,
                standard_error=0.0,
                n_detected=round(power * 100),
                adequate=power >= 0.8,
            )
            for claim in Claim
        )


def analysis(settings: PowerSettings, stub: StubSimulator) -> PowerAnalysis:
    return PowerAnalysis(settings, stub, Seeder(settings.seed), channel_level=True)


def grid_settings(**grid: list[int]) -> PowerSettings:
    base = power_settings().model_copy(update={"n_simulations": 12, "n_bootstrap": 20})
    return base.model_copy(
        update={
            "grid": base.grid.model_copy(
                update={
                    "pairs_per_ruleset": (),
                    "heldout_rulesets": (),
                    "seen_rulesets": (),
                    "contrast_pairs": (),
                }
                | {name: tuple(values) for name, values in grid.items()}
            )
        }
    )


def test_each_sweep_changes_one_factor_and_keeps_the_rest_at_the_base_design() -> None:
    settings = grid_settings(heldout_rulesets=[2, 8], contrast_pairs=[5])
    report = analysis(settings, StubSimulator()).run()
    assert [sweep.factor for sweep in report.sweeps] == [
        Sweep.HELDOUT_RULESETS,
        Sweep.CONTRAST_PAIRS,
    ]
    held_out, contrast = report.sweeps
    assert [point.design.heldout_rulesets for point in held_out.points] == [2, 4, 8]
    assert [point.value for point in held_out.points] == [2, 4, 8]
    assert {point.design.contrast_pairs for point in held_out.points} == {
        settings.design.contrast_pairs
    }
    assert [point.value for point in contrast.points] == [5, settings.design.contrast_pairs]
    assert contrast.points[0].design == settings.design.model_copy(update={"contrast_pairs": 5})
    assert contrast.points[1].design == settings.design
    assert report.base.design == settings.design
    assert report.base.value is None


def test_an_empty_grid_has_the_base_design_and_no_sweep() -> None:
    report = analysis(grid_settings(), StubSimulator()).run()
    assert report.sweeps == ()
    assert report.base.n_pairs == power_settings().design.n_pairs


def test_a_design_that_two_sweeps_share_is_simulated_once() -> None:
    settings = grid_settings(heldout_rulesets=[2, 12], pairs_per_ruleset=[40, 90])
    stub = StubSimulator()
    analysis(settings, stub).run()
    assert len(stub.designs) == len(set(stub.designs)) == 4


def test_the_smallest_adequate_value_is_read_for_the_claims_the_factor_matters_to() -> None:
    settings = grid_settings(heldout_rulesets=[2, 8, 12, 20], contrast_pairs=[5, 50])
    assert settings.design.heldout_rulesets == 4
    report = analysis(settings, StubSimulator()).run()
    held_out = report.sweeps[0]
    required = {item.claim: item.smallest_adequate for item in held_out.required}
    assert required == {
        Claim.GAIN_OVER_FLAT: 8,
        Claim.GAIN_OVER_LLAMA_GUARD: 8,
        Claim.GENERALIZATION_GAP: 8,
    }


def test_no_adequate_value_in_the_grid_is_reported_as_none() -> None:
    report = analysis(grid_settings(heldout_rulesets=[2, 4]), StubSimulator()).run()
    assert {item.smallest_adequate for item in report.sweeps[0].required} == {None}


def test_a_design_has_the_same_result_whatever_else_is_in_the_grid() -> None:
    def base_power(**grid: list[int]) -> tuple[ClaimPower, ...]:
        settings = grid_settings(**grid)
        report = PowerAnalysis(
            settings, simulator(settings), Seeder(settings.seed), channel_level=True
        ).run()
        return report.base.claims

    assert base_power() == base_power(contrast_pairs=[20], heldout_rulesets=[2])


def test_the_report_records_the_settings_it_was_run_with() -> None:
    settings = grid_settings()
    report = analysis(settings, StubSimulator()).run()
    assert isinstance(report, PowerReport)
    assert (report.alpha, report.target_power) == (settings.alpha, settings.target_power)
    assert (report.n_simulations, report.n_bootstrap) == (
        settings.n_simulations,
        settings.n_bootstrap,
    )
    assert report.channel_level


def cross_validation_settings(**grid: list[int]) -> PowerSettings:
    base = grid_settings(**grid)
    design = base.design.model_copy(
        update={"outer_folds": 5, "seen_rulesets": 0, "pairs_per_ruleset": 40}
    )
    return base.model_copy(update={"design": design})


def test_every_point_of_a_cross_validation_sweep_keeps_its_folds_and_has_no_seen_rulesets() -> None:
    settings = cross_validation_settings(heldout_rulesets=[8, 16], pairs_per_ruleset=[20, 100])
    report = analysis(settings, StubSimulator()).run()
    designs = [point.design for sweep in report.sweeps for point in sweep.points] + [
        report.base.design
    ]
    assert {design.outer_folds for design in designs} == {5}
    assert {design.seen_rulesets for design in designs} == {0}
    assert report.base.n_pairs == settings.design.heldout_rulesets * 40


def test_a_null_heldout_share_is_the_even_share_in_its_own_sweep_and_one_cache_key() -> None:
    settings = cross_validation_settings(heldout_pairs_per_ruleset=[40, 20])
    assert settings.design.heldout_pairs_per_ruleset is None
    stub = StubSimulator()
    report = analysis(settings, stub).run()
    sweep = report.sweeps[0]
    assert sweep.factor is Sweep.HELDOUT_PAIRS_PER_RULESET
    assert [point.value for point in sweep.points] == [8, 20, 40]
    assert len(stub.designs) == len(set(stub.designs)) == 3
    assert report.base.design.heldout_pairs_per_ruleset == 8
