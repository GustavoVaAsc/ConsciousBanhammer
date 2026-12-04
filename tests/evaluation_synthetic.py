from typing import Any

from banhammer.evaluation import SyntheticSettings

SECTION: dict[str, Any] = {
    "seed": 7,
    "output_dir": "data/evaluation_synthetic",
    "n_folds": 5,
    "n_rulesets": 10,
    "rules_per_ruleset": 3,
    "channels_per_fold": 2,
    "messages_per_channel": 6,
    "fairness_share": 0.25,
    "sources": [
        {
            "name": "discord_random",
            "share": 0.6,
            "inclusion_probability": 0.1,
            "verdict_probabilities": [0.9, 0.07, 0.025, 0.005],
        },
        {
            "name": "discord_mined",
            "share": 0.4,
            "inclusion_probability": 0.8,
            "verdict_probabilities": [0.3, 0.3, 0.25, 0.15],
        },
    ],
    "models": [
        {"name": "model", "accuracy": 0.8, "confidence_power": 0.7},
        {"name": "flat_baseline", "accuracy": 0.6, "confidence_power": 1.0},
    ],
}


def synthetic_settings(**updates: Any) -> SyntheticSettings:
    return SyntheticSettings.model_validate(SECTION | updates)
