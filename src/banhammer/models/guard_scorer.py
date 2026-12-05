"""Scoring prompts with the guard: one forward pass per pair, read from token log-probabilities."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from banhammer.core.constants import Verdict
from banhammer.models.batching import LengthGroupedBatcher
from banhammer.models.constants import SEVERITY_COUNT, VERDICT_COUNT
from banhammer.models.errors import GuardVocabularyError
from banhammer.models.guard_autocast import guard_autocast
from banhammer.models.guard_batching import GuardBatch, LeftPaddingCollator, batchable
from banhammer.models.guard_vocabulary import GuardVocabulary
from banhammer.models.joint_decoder import JointDecoder


@dataclass(frozen=True)
class GuardScores:
    """What the guard says about a list of prompts, in the order of the list.

    `pair_log_probabilities[i, v, s]` is the log-probability of the answer code of the cell
    `(v, s)` among the 16 codes, so the rows sum to 1 after `exp`. `rule_positions[i]` is the
    position, in the ruleset of prompt `i`, of the rule the guard would cite, `None` where no rule
    was asked for or the decoded verdict is V0.
    """

    pair_log_probabilities: Tensor
    rule_positions: tuple[int | None, ...]


class GuardScorer:
    """Reads the guard's answer to a prompt from the logits of one position, not by generating.

    The first pass runs the prompt and takes the logits of the 16 answer codes at its last
    position, renormalised among themselves. When rules are asked for, the code the joint decode
    picks (the best valid cell, which no temperature changes) and the lead of the rule line are
    appended to the cached prompt, a step of a few tokens, and the logits of the number tokens of
    the ruleset's rules are read at its last position, renormalised among themselves: the cited
    rule can only be one of the ruleset's. The prompt is never run twice. Prompts are batched by
    length and left padded, and the results are put back in the order of the prompts. The pass
    runs under inference mode and autocast; the model is left in the mode it was in.
    """

    def __init__(
        self,
        vocabulary: GuardVocabulary,
        batcher: LengthGroupedBatcher,
        device: torch.device,
        autocast_dtype: torch.dtype,
    ) -> None:
        """Take the vocabulary, the length-grouped batcher, the device and the autocast dtype."""
        self._vocabulary = vocabulary
        self._batcher = batcher
        self._device = device
        self._autocast_dtype = autocast_dtype
        self._collator = LeftPaddingCollator(vocabulary.pad_id)
        self._decoder = JointDecoder()
        self._codes = torch.tensor(vocabulary.code_ids)

    def score(
        self,
        model: nn.Module,
        prompts: Sequence[Sequence[int]],
        rule_counts: Sequence[int] | None = None,
    ) -> GuardScores:
        """Score `prompts`; `rule_counts[i]` is the number of rules of prompt `i`'s ruleset.

        Raises:
            GuardVocabularyError: A ruleset has more rules than the vocabulary has numbers.
        """
        if rule_counts is not None and max(rule_counts, default=0) > len(
            self._vocabulary.rule_number_ids
        ):
            message = "a ruleset has more rules than the vocabulary has rule numbers"
            raise GuardVocabularyError(message)
        pairs = torch.empty(len(prompts), VERDICT_COUNT, SEVERITY_COUNT)
        positions: list[int | None] = [None] * len(prompts)
        was_training = model.training
        model.eval()
        try:
            for indices in self._batcher.batches(batchable(prompts)):
                batch = self._collator.collate([prompts[index] for index in indices])
                counts = None if rule_counts is None else [rule_counts[index] for index in indices]
                batch_pairs, batch_positions = self._score_batch(
                    model, batch.to(self._device), counts
                )
                pairs[torch.tensor(indices)] = batch_pairs.cpu()
                for index, position in zip(indices, batch_positions, strict=True):
                    positions[index] = position
        finally:
            model.train(was_training)
        return GuardScores(pairs, tuple(positions))

    def _score_batch(
        self, model: nn.Module, batch: GuardBatch, rule_counts: Sequence[int] | None
    ) -> tuple[Tensor, list[int | None]]:
        with torch.inference_mode(), guard_autocast(self._device, self._autocast_dtype):
            output = model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
                use_cache=rule_counts is not None,
                logits_to_keep=1,
            )
            codes = self._codes.to(batch.input_ids.device)
            log_probabilities = F.log_softmax(output.logits[:, -1, :].float()[:, codes], dim=-1)
            pairs = log_probabilities.reshape(-1, VERDICT_COUNT, SEVERITY_COUNT)
            if rule_counts is None:
                return pairs, [None] * pairs.shape[0]
            return pairs, self._cited_positions(model, batch, output, pairs, rule_counts)

    def _cited_positions(
        self,
        model: nn.Module,
        batch: GuardBatch,
        output: CausalLMOutputWithPast,
        pairs: Tensor,
        rule_counts: Sequence[int],
    ) -> list[int | None]:
        decision = self._decoder.decode_pairs(pairs)
        cells = decision.verdicts * SEVERITY_COUNT + decision.severities
        device = batch.input_ids.device
        lead = torch.tensor(self._vocabulary.first_rule_lead_ids, device=device)
        appended = torch.cat(
            [self._codes.to(device)[cells].unsqueeze(1), lead.expand(cells.shape[0], -1)], dim=1
        )
        next_positions = batch.attention_mask.sum(dim=1, keepdim=True) + torch.arange(
            appended.shape[1], device=device
        )
        ones = torch.ones_like(appended)
        step = model(
            input_ids=appended,
            attention_mask=torch.cat([batch.attention_mask, ones], dim=1),
            position_ids=next_positions,
            cache=output.cache,
            use_cache=False,
            logits_to_keep=1,
        )
        numbers = torch.tensor(self._vocabulary.rule_number_ids, device=device)
        logits = step.logits[:, -1, :].float()
        cited: list[int | None] = []
        for row, count in enumerate(rule_counts):
            if decision.verdicts[row].item() == Verdict.V0.ordinal or count < 1:
                cited.append(None)
            else:
                cited.append(int(logits[row, numbers[:count]].argmax().item()))
        return cited
