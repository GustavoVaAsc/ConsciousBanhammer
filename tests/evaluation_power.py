import numpy as np

from banhammer.evaluation import (
    BootstrapShape,
    ClusterBootstrap,
    ClusteredOutcomes,
    DecisionMetricSuite,
    DesignSimulator,
    PowerSettings,
    StudyDesign,
    SyntheticStudy,
)

N_SIMULATIONS = 40
N_BOOTSTRAP = 40
TARGET_POWER = 0.8

SETTINGS = {
    "output_dir": "power",
    "seed": 3,
    "alpha": 0.05,
    "target_power": TARGET_POWER,
    "n_simulations": N_SIMULATIONS,
    "n_bootstrap": N_BOOTSTRAP,
    "design": {
        "heldout_rulesets": 4,
        "seen_rulesets": 4,
        "pairs_per_ruleset": 40,
        "pairs_per_channel": 10,
        "contrast_pairs": 30,
        "outer_folds": None,
        "heldout_pairs_per_ruleset": None,
    },
    "effects": {
        "heldout_accuracy": 0.65,
        "gain_over_flat": 0.05,
        "gain_over_llama_guard": 0.05,
        "seen_accuracy": 0.75,
        "contrast_accuracy": 0.4,
        "llama_guard_contrast_accuracy": 0.2,
    },
    "correlation": {
        "icc_ruleset": 0.08,
        "icc_channel": 0.05,
        "cluster_agreement": 0.9,
        "pair_agreement": 0.5,
    },
    "grid": {
        "pairs_per_ruleset": [30, 90],
        "heldout_pairs_per_ruleset": [],
        "heldout_rulesets": [3],
        "seen_rulesets": [],
        "contrast_pairs": [20],
    },
}
NO_EFFECT = {
    "gain_over_flat": 0.0,
    "gain_over_llama_guard": 0.0,
    "seen_accuracy": 0.65,
    "llama_guard_contrast_accuracy": 0.4,
}
HUGE_EFFECT = {
    "heldout_accuracy": 0.95,
    "gain_over_flat": 0.45,
    "gain_over_llama_guard": 0.45,
    "seen_accuracy": 0.99,
    "contrast_accuracy": 0.9,
    "llama_guard_contrast_accuracy": 0.05,
}


def power_settings(
    effects: dict[str, float] | None = None,
    correlation: dict[str, float] | None = None,
    design: dict[str, int | None] | None = None,
) -> PowerSettings:
    document = {
        **SETTINGS,
        "effects": SETTINGS["effects"] | (effects or {}),
        "correlation": SETTINGS["correlation"] | (correlation or {}),
        "design": SETTINGS["design"] | (design or {}),
    }
    return PowerSettings.model_validate(document)


def simulator(settings: PowerSettings, *, channel_level: bool = True) -> DesignSimulator:
    return DesignSimulator(
        SyntheticStudy(settings.effects, ClusteredOutcomes(settings.correlation)),
        ClusterBootstrap(
            settings.bootstrap_settings(BootstrapShape(channel_level=channel_level)),
            DecisionMetricSuite(),
        ),
        settings.n_simulations,
        settings.target_power,
    )


def powers(settings: PowerSettings, seed: int = 0) -> dict[str, float]:
    design: StudyDesign = settings.design
    result = simulator(settings).simulate(design, np.random.default_rng(seed))
    return {item.claim.value: item.power for item in result}


def study(settings: PowerSettings | None = None) -> SyntheticStudy:
    settings = settings or power_settings()
    return SyntheticStudy(settings.effects, ClusteredOutcomes(settings.correlation))


def design(**changes: int | None) -> StudyDesign:
    return power_settings(design=changes).design
