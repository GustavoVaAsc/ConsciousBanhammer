"""The rule-conditioned cross-encoder: one forward pass over all items of a message (doc 6.1)."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from banhammer.models.batching import ModelBatch
from banhammer.models.constants import VERDICT_COUNT
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.multi_task_loss import MultiTaskLoss
from banhammer.models.outputs import ClassifierOutput, LossBreakdown, MessageScores, Prediction
from banhammer.models.pooled_encoder import PooledEncoder
from banhammer.models.settings import ModelsSettings

NO_ITEM = -1


class RuleConditionedClassifier(nn.Module):
    """A shared encoder over every (message, rule item) input, with three heads.

    A violation head and a severity head score each item; the element-wise max of the item
    embeddings of a message feeds the verdict head. The citation is the item with the top
    violation score and the severity is that of the cited item (doc 6.1). All items of a message
    must be in the same batch, because the max pooling needs them together.

    Call `eval()` before `predict`, which does not change the mode of the module. `forward` has
    no side effects. Temperature scaling (D9) is applied to the logits of `scores` after
    training and is not part of this module.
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
        self.violation_head = nn.Linear(hidden_size, 1, device=device, dtype=dtype)
        self.severity_head = nn.Linear(hidden_size, 1, device=device, dtype=dtype)
        self.verdict_head = nn.Linear(hidden_size, VERDICT_COUNT, device=device, dtype=dtype)
        self.objective = MultiTaskLoss(settings.loss).to(device)
        self._decoder = JointDecoder()

    def forward(self, batch: ModelBatch) -> ClassifierOutput:
        """Score every item of the batch and every message."""
        pooled = self.dropout(self.encoder(batch.input_ids, batch.attention_mask))
        item_rows = self._item_rows(batch)
        dense = pooled.new_zeros(batch.message_count, batch.max_items, pooled.shape[-1])
        dense[batch.message_index, batch.item_slot] = pooled
        message_embedding = dense.masked_fill(
            (item_rows == NO_ITEM).unsqueeze(-1), float("-inf")
        ).amax(dim=1)
        return ClassifierOutput(
            violation_logits=self.violation_head(pooled).squeeze(-1),
            severity_scores=self.severity_head(pooled).squeeze(-1),
            verdict_logits=self.verdict_head(message_embedding),
            item_rows=item_rows,
        )

    def loss(self, output: ClassifierOutput, batch: ModelBatch) -> LossBreakdown:
        """The loss of `output` against the labels of `batch`.

        Raises:
            InvalidBatchError: The batch has no labels.
        """
        breakdown: LossBreakdown = self.objective(
            output.severity_scores,
            output.verdict_logits,
            batch.targets,
            violation_logits=output.violation_logits,
        )
        return breakdown

    def batch_loss(self, batch: ModelBatch) -> LossBreakdown:
        """The forward pass and the loss of a labelled batch, in one call.

        Raises:
            InvalidBatchError: The batch has no labels.
        """
        return self.loss(self(batch), batch)

    def scores(self, batch: ModelBatch) -> MessageScores:
        """The verdict logits, the severity log-probabilities of the cited item and the cited row.

        Runs under `torch.inference_mode()`, so the tensors are inference tensors: clone them
        before fitting anything on them (temperature scaling, D9). Both score tensors are float32
        under any autocast dtype and whatever the dtype of the weights (the cutpoint model casts
        its input), which a test pins.
        """
        with torch.inference_mode():
            output = self(batch)
            cited = self._cited_rows(output, batch)
            return MessageScores(
                verdict_logits=output.verdict_logits.float(),
                severity_log_probabilities=self.objective.severity.log_probabilities(
                    output.severity_scores[cited]
                ),
                citation_rows=cited,
            )

    def predict(self, batch: ModelBatch) -> Prediction:
        """Verdict, severity and cited row of every message, under `torch.inference_mode()`."""
        with torch.inference_mode():
            scores = self.scores(batch)
            decision = self._decoder.decode(
                F.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
            )
        return Prediction(
            verdicts=decision.verdicts,
            severities=decision.severities,
            citation_rows=scores.citation_rows,
            off_grid_share=decision.off_grid_share,
        )

    @staticmethod
    def _item_rows(batch: ModelBatch) -> Tensor:
        rows = torch.arange(batch.message_index.numel(), device=batch.message_index.device)
        item_rows = torch.full(
            (batch.message_count, batch.max_items), NO_ITEM, device=rows.device, dtype=torch.long
        )
        item_rows[batch.message_index, batch.item_slot] = rows
        return item_rows

    @staticmethod
    def _cited_rows(output: ClassifierOutput, batch: ModelBatch) -> Tensor:
        dense = output.violation_logits.new_full(
            (batch.message_count, batch.max_items), float("-inf")
        )
        dense[batch.message_index, batch.item_slot] = output.violation_logits
        slots = dense.argmax(dim=1)
        return output.item_rows[torch.arange(batch.message_count, device=slots.device), slots]
