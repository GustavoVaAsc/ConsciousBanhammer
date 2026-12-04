"""The flat baseline: the same encoder on the message alone, with a verdict and a severity head."""

import torch
import torch.nn.functional as F
from torch import nn

from banhammer.models.batching import ModelBatch
from banhammer.models.constants import VERDICT_COUNT
from banhammer.models.errors import InvalidBatchError
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.multi_task_loss import MultiTaskLoss
from banhammer.models.outputs import BaselineOutput, LossBreakdown, MessageScores, Prediction
from banhammer.models.pooled_encoder import PooledEncoder
from banhammer.models.settings import ModelsSettings


class FlatBaseline(nn.Module):
    """Reads one input per message, with no rule and no parent, and predicts verdict and severity.

    It is the comparison of the rule-conditioned classifier (proposal 7.7): same encoder, same
    ordinal severity loss and joint decode, but no rule items, so no violation head, no max
    pooling and no citation. A batch holds one row per message, built with
    `InputBuilder.encode_message_alone`. Call `eval()` before `predict`.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        settings: ModelsSettings,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Move the injected `encoder` to `device` and `dtype` and build the heads there."""
        super().__init__()
        self.encoder = PooledEncoder(encoder.to(device=device, dtype=dtype))
        self.dropout = nn.Dropout(settings.head_dropout)
        self.severity_head = nn.Linear(hidden_size, 1, device=device, dtype=dtype)
        self.verdict_head = nn.Linear(hidden_size, VERDICT_COUNT, device=device, dtype=dtype)
        self.objective = MultiTaskLoss(settings.loss).to(device)
        self._decoder = JointDecoder()

    def forward(self, batch: ModelBatch) -> BaselineOutput:
        """Score every message.

        Raises:
            InvalidBatchError: A message has more than one input.
        """
        if batch.max_items != 1:
            message = "the flat baseline takes one input per message"
            raise InvalidBatchError(message)
        pooled = self.dropout(self.encoder(batch.input_ids, batch.attention_mask))
        return BaselineOutput(
            severity_scores=self.severity_head(pooled).squeeze(-1),
            verdict_logits=self.verdict_head(pooled),
        )

    def loss(self, output: BaselineOutput, batch: ModelBatch) -> LossBreakdown:
        """The severity and verdict terms of the loss; the violation term is 0.

        Raises:
            InvalidBatchError: The batch has no labels.
        """
        breakdown: LossBreakdown = self.objective(
            output.severity_scores, output.verdict_logits, batch.targets
        )
        return breakdown

    def batch_loss(self, batch: ModelBatch) -> LossBreakdown:
        """The forward pass and the loss of a labelled batch, in one call.

        Raises:
            InvalidBatchError: A message has more than one input, or the batch has no labels.
        """
        return self.loss(self(batch), batch)

    def scores(self, batch: ModelBatch) -> MessageScores:
        """The verdict logits and the severity log-probabilities, under inference mode.

        Both are float32 under any autocast dtype and whatever the dtype of the weights.
        """
        with torch.inference_mode():
            output = self(batch)
            return MessageScores(
                verdict_logits=output.verdict_logits.float(),
                severity_log_probabilities=self.objective.severity.log_probabilities(
                    output.severity_scores
                ),
                citation_rows=None,
            )

    def predict(self, batch: ModelBatch) -> Prediction:
        """Verdict and severity of every message, decoded on the grid, under inference mode."""
        with torch.inference_mode():
            scores = self.scores(batch)
            decision = self._decoder.decode(
                F.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
            )
        return Prediction(
            verdicts=decision.verdicts,
            severities=decision.severities,
            citation_rows=None,
            off_grid_share=decision.off_grid_share,
        )
