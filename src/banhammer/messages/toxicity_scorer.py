"""The toxicity score of a text: the contract and its Hugging Face implementation (D44)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, Self

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banhammer.core.model_snapshot import download_snapshot, verify_snapshot
from banhammer.core.pickle_weights import PickleWeightsConverter
from banhammer.messages.errors import MiningError
from banhammer.messages.mining_settings import ToxicitySettings


class ToxicityScorer(Protocol):
    """Gives each text a probability of being toxic, between 0 and 1."""

    def score(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """One probability per text, in the order of `texts`."""
        ...


class TransformersToxicityScorer:
    """A sequence-classification model that scores the toxic class, loaded from a snapshot.

    The model loads offline from safetensors without remote code (H16): the model of the
    settings ships only a pickle, so `from_hub` converts it through `PickleWeightsConverter`
    (hash-checked, `weights_only`). Its tokenizer is the one of `settings.tokenizer_model`, a
    snapshot that ships `tokenizer.json`: the model's own repository holds only a sentencepiece
    file, which the snapshot allow-list excludes. The score is the sigmoid of the logit of
    `settings.label_index`, whose name must be `settings.label_name`. Texts are scored in batches
    of `settings.batch_size`, shortest first so each batch pads little, and cut at
    `settings.max_length` tokens; the scores come back in the order of the texts.
    """

    def __init__(
        self,
        settings: ToxicitySettings,
        device: torch.device,
        model_dir: Path,
        tokenizer_dir: Path,
    ) -> None:
        """Load the model of `model_dir` and the tokenizer of `tokenizer_dir` onto `device`.

        Raises:
            ModelSnapshotError: A directory holds a file outside the allowed patterns.
            MiningError: The label at `label_index` is not `label_name`, or the tokenizer's
                vocabulary is not exactly the size of the model's embeddings.
        """
        verify_snapshot(model_dir)
        verify_snapshot(tokenizer_dir)
        self._settings = settings
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir, trust_remote_code=False, local_files_only=True
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, trust_remote_code=False, local_files_only=True, use_safetensors=True
        ).to(device)
        self._model.eval()
        self._check_model(settings)

    @classmethod
    def from_hub(cls, settings: ToxicitySettings, device: torch.device) -> Self:
        """Fetch the pinned model and tokenizer named in `settings` and load them onto `device`."""
        model_dir = PickleWeightsConverter(settings.converted_dir).prepare(
            settings.model, settings.revision
        )
        tokenizer_dir = download_snapshot(settings.tokenizer_model, settings.tokenizer_revision)
        return cls(settings, device, model_dir, tokenizer_dir)

    def score(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """The probability that each text is toxic, in the order of `texts`."""
        if not texts:
            return np.empty(0, dtype=np.float32)
        order = np.argsort([len(text) for text in texts], kind="stable")
        batch = self._settings.batch_size
        scores = np.concatenate(
            [
                self._score_batch([texts[i] for i in order[start : start + batch]])
                for start in range(0, len(texts), batch)
            ]
        )
        restored = np.empty_like(scores)
        restored[order] = scores
        return restored

    def _check_model(self, settings: ToxicitySettings) -> None:
        label = self._model.config.id2label.get(settings.label_index)
        if label != settings.label_name:
            message = (
                f"{settings.model}: output {settings.label_index} is {label!r}, "
                f"params.yaml expects {settings.label_name!r}"
            )
            raise MiningError(message)
        if len(self._tokenizer) != self._model.config.vocab_size:
            message = (
                f"{settings.tokenizer_model}: the vocabulary has {len(self._tokenizer)} entries, "
                f"{settings.model} has {self._model.config.vocab_size} embeddings"
            )
            raise MiningError(message)

    def _score_batch(self, texts: Sequence[str]) -> NDArray[np.float32]:
        encoded = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self._settings.max_length,
            return_tensors="pt",
        ).to(self._device)
        with torch.inference_mode():
            logits = self._model(**encoded).logits[:, self._settings.label_index]
        return torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32)
