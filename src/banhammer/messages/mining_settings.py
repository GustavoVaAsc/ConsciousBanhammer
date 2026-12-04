"""The `mining` section of `params.yaml` (D44): the six signals, the tiers and where it writes.

Every download the section names (the toxicity model, the HurtLex files, the scam lists) is
pinned by a commit or a checksum, and a run refuses while one is still the all-zero placeholder
(`pinned.py`). The tracked files of the owner (`regional_file`, `seeds_file`) carry no pin.
"""

from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from banhammer.core.settings import SettingsModel
from banhammer.messages.constants import HurtlexLevel, Tier
from banhammer.messages.pinned import PinnedChecksum, PinnedCommit
from banhammer.messages.settings import LanguageSettings


class PinnedFile(SettingsModel):
    """A local file that one run reads, with the sha256 it must have."""

    path: Path
    sha256: PinnedChecksum


class ToxicitySettings(SettingsModel):
    """The toxicity classifier: a Hugging Face model at a pinned commit, and its tokenizer.

    The model ships only `pytorch_model.bin`, which `core.pickle_weights` converts into a
    safetensors snapshot under `converted_dir` (its sha256 is recorded in `PICKLE_ONLY_WEIGHTS`).
    Its tokenizer is the one of `tokenizer_model` at `tokenizer_revision`, because the model's own
    repository holds only a sentencepiece file. `label_index` is the output column that holds the
    class named `label_name` in the model's `config.json`; the score of a message is the sigmoid
    of that logit.
    """

    model: str = Field(min_length=1)
    revision: PinnedCommit
    tokenizer_model: str = Field(min_length=1)
    tokenizer_revision: PinnedCommit
    converted_dir: Path
    batch_size: int = Field(gt=0)
    max_length: int = Field(gt=0)
    label_index: int = Field(ge=0)
    label_name: str = Field(min_length=1)


class LexiconSettings(SettingsModel):
    """The lexicons that choose candidates: HurtLex ES and EN, and the owner's regional list.

    HurtLex is CC BY-NC-SA 4.0: it only chooses which messages are labelled and is never
    shipped or redistributed (D44). `hurtlex_levels` are the HurtLex levels whose lemmas are
    used. `regional_file` is a tracked text file, one term a line.
    """

    hurtlex_es: PinnedFile
    hurtlex_en: PinnedFile
    hurtlex_levels: tuple[HurtlexLevel, ...] = Field(min_length=1)
    regional_file: Path


class ScamSettings(SettingsModel):
    """The two MIT-licensed scam-domain lists, each a JSON file `{"domains": [...]}`.

    A message that links a domain of `confirmed` scores 1 and lands in the critical tier; one that
    links a domain of `suspicious` scores less and lands in the weak tier.
    """

    confirmed: PinnedFile
    suspicious: PinnedFile


class NeighbourSettings(SettingsModel):
    """The LaBSE neighbours of the owner-confirmed positives.

    `seeds_file` is a tracked JSON Lines file of the ids of confirmed positive pool messages
    (ids only, never text); an empty file switches the signal off. The score of a message is its
    cosine to the nearest of the `k` seeds it is compared with.
    """

    seeds_file: Path
    k: int = Field(gt=0)
    chunk_size: int = Field(gt=0)


class TierSettings(SettingsModel):
    """When a candidate is `strong` or `weak`, and how many messages each tier contributes.

    A message is `strong` at a toxicity score of `toxicity_strong` or a neighbour cosine of
    `neighbour_min_cosine`, and `weak` at `toxicity_weak` or a lexicon match. The quotas are the
    sizes of the simple random draws of each tier (`critical_quota`, `strong_quota`,
    `weak_quota`); a tier with fewer candidates than its quota is taken whole.
    """

    toxicity_strong: float = Field(gt=0, le=1)
    toxicity_weak: float = Field(gt=0, le=1)
    neighbour_min_cosine: float = Field(gt=0, le=1)
    critical_quota: int = Field(ge=0)
    strong_quota: int = Field(ge=0)
    weak_quota: int = Field(ge=0)

    @model_validator(mode="after")
    def _weak_is_not_above_strong(self) -> Self:
        if self.toxicity_weak > self.toxicity_strong:
            message = "toxicity_weak must not exceed toxicity_strong"
            raise ValueError(message)
        return self

    def quota(self, tier: Tier) -> int:
        """The size of the draw of `tier`; `none` has no draw."""
        return {
            Tier.CRITICAL: self.critical_quota,
            Tier.STRONG: self.strong_quota,
            Tier.WEAK: self.weak_quota,
            Tier.NONE: 0,
        }[tier]


class MiningSettings(SettingsModel):
    """The whole `mining` section: where it writes, the chunk it scores at a time, the signals."""

    output_dir: Path
    chunk_rows: int = Field(gt=0)
    toxicity: ToxicitySettings
    lexicon: LexiconSettings
    scam: ScamSettings
    neighbours: NeighbourSettings
    tiers: TierSettings


class MiningLocationSettings(SettingsModel):
    """The one `mining` key a downstream stage reads: where the mining artifacts are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class StrataSettings(SettingsModel):
    """The one `messages.sampling` key mining reads: the number of channel-size strata."""

    model_config = ConfigDict(extra="ignore")

    strata: int = Field(gt=0)


class MiningPoolSettings(SettingsModel):
    """The `messages` keys mining reads: where the frozen pool is and how it was stratified."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    language: LanguageSettings
    sampling: StrataSettings
