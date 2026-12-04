"""The validation score of a model during training: the verdict QWK of its decoded verdicts."""

from collections.abc import Sequence
from typing import Protocol

import torch
import torch.nn.functional as F

from banhammer.models.errors import InvalidBatchError
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.records import EncodedMessage
from banhammer.models.scoring import ScoreCollector
from banhammer.models.trainable_model import TrainableModel
from banhammer.models.validation_metric import verdict_quadratic_kappa


class ValidationScorer(Protocol):
    """Anything that scores a model on held-out rows with a number that should go up.

    `ValidationEvaluator` is the one used for training; a test double stands in for it to script
    the scores of the epochs.
    """

    def score(self, model: TrainableModel) -> float:
        """The validation score of `model`; `nan` where it is undefined."""
        ...


class ValidationEvaluator:
    """Scores a model by the quadratic kappa between the gold and the decoded verdicts (D26, D30).

    The verdicts are decoded jointly with the severity on the valid grid (D7) from the
    uncalibrated logits (temperature 1), because early stopping runs before the temperature is
    fitted. The temperature changes no argmax of the verdict head alone, but it does rescale the
    verdict log-probabilities against the fixed severity log-probabilities in the joint decode, so
    it can flip a decoded verdict: this kappa is a selection score, not the kappa of the final
    predictions.

    The kappa is unweighted, although the training loss and the temperature fit use the sample
    weights (`1 / inclusion_probability`). D26 and D30 name the plain QWK as the selection metric,
    and a weighted kappa would let the few rows with a large weight (thinned negatives) decide the
    epoch on a small validation set. The unbiased, weighted estimate belongs to the final
    evaluation. The messages must carry labels.
    """

    def __init__(
        self, collector: ScoreCollector, decoder: JointDecoder, messages: Sequence[EncodedMessage]
    ) -> None:
        """Take the collector, the decoder and the labelled validation messages.

        Raises:
            InvalidBatchError: A message has no labels.
        """
        if any(message.labels is None for message in messages):
            text = "the validation messages must be labelled"
            raise InvalidBatchError(text)
        self._collector = collector
        self._decoder = decoder
        self._messages = list(messages)
        self._gold = torch.tensor(
            [message.labels.verdict.ordinal for message in messages if message.labels is not None],
            dtype=torch.long,
        )

    def score(self, model: TrainableModel) -> float:
        """The verdict QWK of `model` on the validation messages."""
        scores = self._collector.collect(model, self._messages)
        decision = self._decoder.decode(
            F.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
        )
        return verdict_quadratic_kappa(self._gold, decision.verdicts)
