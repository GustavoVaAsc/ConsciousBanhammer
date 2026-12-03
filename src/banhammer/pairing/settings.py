"""The `pairing` section of `params.yaml` (S3): partitions, held-out rulesets and pair sampling.

The section is read through one view per stage (`PairingBuildSettings`, `InvariantSettings`), so
DVC reruns a stage only when a key it reads changes (H7). The random seed is `core.seed`; the
streams that draw from it are named in `constants.py`.
"""

from pathlib import Path

from pydantic import ConfigDict, Field, field_validator

from banhammer.core.constants import Language
from banhammer.core.settings import SettingsModel
from banhammer.pairing.constants import MIN_FOLDS


class HoldoutSettings(SettingsModel):
    """How many rulesets of each language are held out as the fixed test partition (D11)."""

    en: int = Field(ge=0)
    es: int = Field(ge=0)

    def count(self, language: Language) -> int:
        """The number of held-out rulesets of `language`."""
        return {Language.EN: self.en, Language.ES: self.es}[language]


class PairingBuildSettings(SettingsModel):
    """The `pairing` keys the build stage reads: where it writes, the folds, the held-out rulesets.

    `n_folds` is the number of grouped cross-validation folds (D11: 5). `holdout` counts the
    held-out rulesets per language. `holdout_pinned` names the held-out rulesets by id: empty
    leaves the choice to a seeded draw spread over the platforms, otherwise the ids are exactly
    the held-out rulesets and the count per language must equal `holdout`. Each ruleset is paired
    with up to `messages_per_ruleset` messages of its own language from its own partition
    (proposal 4.6: 200 to 500).
    `repair_max_tries` bounds the swaps tried to give every held-out ruleset a canonical cluster
    that no training ruleset has (D11 step 3). `placement_tolerance` is the fraction of its target
    that a partition may exceed to take a channel whose duplicate groups it already holds, which
    cuts fewer groups (see `MessagePartitioner`).
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    n_folds: int = Field(ge=MIN_FOLDS)
    holdout: HoldoutSettings
    holdout_pinned: tuple[str, ...]
    messages_per_ruleset: int = Field(gt=0)
    repair_max_tries: int = Field(ge=0)
    placement_tolerance: float = Field(ge=0, le=1)

    @field_validator("holdout_pinned")
    @classmethod
    def _pinned_ids_are_distinct(cls, ruleset_ids: tuple[str, ...]) -> tuple[str, ...]:
        repeated = sorted(
            {ruleset_id for ruleset_id in ruleset_ids if ruleset_ids.count(ruleset_id) > 1}
        )
        if repeated:
            message = f"rulesets pinned more than once: {repeated}"
            raise ValueError(message)
        return ruleset_ids


class InvariantSettings(SettingsModel):
    """The `pairing` keys the split invariant suite reads: the artifacts, the plan and tolerances.

    The suite checks the artifacts against the plan that built them (`n_folds`, `holdout`,
    `messages_per_ruleset`), read here from `params.yaml` and not from the manifest the build
    wrote. A fold's pair count may differ from the mean of the folds by at most
    `fold_size_tolerance` of that mean, and the Spanish share of the held-out rulesets from the
    Spanish share of the training rulesets by at most `holdout_share_tolerance` (proposal 4.2,
    D28).
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    n_folds: int = Field(ge=MIN_FOLDS)
    holdout: HoldoutSettings
    messages_per_ruleset: int = Field(gt=0)
    fold_size_tolerance: float = Field(ge=0)
    holdout_share_tolerance: float = Field(ge=0, le=1)


class PairingSettings(PairingBuildSettings, InvariantSettings):
    """The whole `pairing` section of `params.yaml`: the join of the two stage views."""

    model_config = ConfigDict(extra="forbid")
