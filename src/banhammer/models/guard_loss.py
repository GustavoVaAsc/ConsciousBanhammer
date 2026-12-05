"""The loss of the guard: the negative log-likelihood of the answer tokens, and only of them."""

import torch.nn.functional as F
from torch import Tensor

from banhammer.models.constants import IGNORE_INDEX
from banhammer.models.errors import InvalidBatchError
from banhammer.models.guard_batching import GuardBatch
from banhammer.models.weighting import weighted_mean


class AnswerLoss:
    """The weighted mean over the rows of the summed NLL of each row's answer tokens.

    The logits are those of the last `GuardBatch.keep` positions, which is where the answers are
    (the prompts are left padded), so the vocabulary-wide logits of the prompt are never made.
    The token before each answer token predicts it, so the last position's logits are not used.
    Padding to the left of a shorter answer is ignored. The weight of a row is that of the
    example (`1 / inclusion_probability`), and with equal weights this is the plain mean.
    """

    def __call__(self, logits: Tensor, batch: GuardBatch) -> Tensor:
        """The loss of a batch given the logits of its last `batch.keep` positions.

        Raises:
            InvalidBatchError: The batch has no targets or no weights, or the logits are not
                those of `batch.keep` positions.
        """
        if batch.targets is None or batch.weights is None:
            message = "the loss needs a batch with targets and weights"
            raise InvalidBatchError(message)
        if logits.shape[1] != batch.keep:
            message = f"expected the logits of {batch.keep} positions, got {logits.shape[1]}"
            raise InvalidBatchError(message)
        token_loss = F.cross_entropy(
            logits[:, :-1, :].float().transpose(1, 2),
            batch.targets,
            ignore_index=IGNORE_INDEX,
            reduction="none",
        )
        return weighted_mean(token_loss.sum(dim=1), batch.weights.to(token_loss.device))
