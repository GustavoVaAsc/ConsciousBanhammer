import pytest
import torch

from banhammer.models.batching import LengthGroupedBatcher
from banhammer.models.errors import GuardVocabularyError, InvalidBatchError
from banhammer.models.guard_batching import LeftPaddingCollator
from banhammer.models.guard_scorer import GuardScorer
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.settings import BatchingSettings
from guard_tiny import tiny_llama
from models_guard import builder, example, ruleset, sentence, vocabulary

CPU = torch.device("cpu")
RESERVE = builder().scoring_reserve


def prompts(count: int) -> list[tuple[int, ...]]:
    guard = builder()
    rules = ruleset()
    return [
        guard.prompt(
            example(text=sentence(*range(index, index + 3 + index))),
            rules,
            with_context=False,
            reserve=RESERVE,
        ).ids
        for index in range(count)
    ]


def scorer(max_rows: int = 3) -> GuardScorer:
    return GuardScorer(
        vocabulary(),
        LengthGroupedBatcher(BatchingSettings(max_rows=max_rows, chunk_factor=1)),
        CPU,
        torch.float32,
    )


def last_logits(model: torch.nn.Module, ids: list[int]) -> torch.Tensor:
    with torch.inference_mode():
        return model(input_ids=torch.tensor([ids])).logits[0, -1].float()


def test_the_collator_pads_on_the_left_and_counts_positions_from_the_first_real_token() -> None:
    batch = LeftPaddingCollator(9).collate([[1, 2, 3], [4]], answer_lengths=[2, 1], weights=[1, 2])
    assert batch.input_ids.tolist() == [[1, 2, 3], [9, 9, 4]]
    assert batch.attention_mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    assert batch.position_ids.tolist() == [[0, 1, 2], [0, 0, 0]]
    assert batch.targets is not None
    assert batch.targets.tolist() == [[2, 3], [-100, 4]]
    assert batch.keep == 3
    assert batch.token_count == 4


def test_the_collator_refuses_an_answer_longer_than_its_sequence_and_an_empty_batch() -> None:
    collator = LeftPaddingCollator(0)
    with pytest.raises(InvalidBatchError):
        collator.collate([[1, 2]], answer_lengths=[3])
    with pytest.raises(InvalidBatchError):
        collator.collate([])


def test_the_pair_scores_are_a_distribution_over_the_sixteen_codes_in_prompt_order() -> None:
    model = tiny_llama()
    texts = prompts(5)
    scores = scorer().score(model, texts)
    assert scores.pair_log_probabilities.shape == (5, 4, 4)
    assert torch.allclose(scores.pair_log_probabilities.exp().sum(dim=(1, 2)), torch.ones(5))
    assert scores.rule_positions == (None,) * 5
    codes = list(vocabulary().code_ids)
    for index in (0, 3, 4):
        expected = torch.log_softmax(last_logits(model, list(texts[index]))[codes], dim=-1)
        assert torch.allclose(scores.pair_log_probabilities[index].flatten(), expected, atol=1e-4)


def test_the_cited_rule_is_read_from_the_same_prompt_extended_by_the_chosen_code() -> None:
    model = tiny_llama(3)
    vocab = vocabulary()
    texts = prompts(6)
    count = 3
    scores = scorer().score(model, texts, [count] * len(texts))
    assert len(scores.rule_positions) == len(texts)
    checked = 0
    for index, position in enumerate(scores.rule_positions):
        pairs = scores.pair_log_probabilities[index : index + 1]
        cell = int(
            pairs.masked_fill(~torch.tensor(valid_cells()), float("-inf")).flatten().argmax()
        )
        if cell == 0:
            assert position is None
            continue
        full = [*texts[index], vocab.code_ids[cell], *vocab.first_rule_lead_ids]
        numbers = list(vocab.rule_number_ids[:count])
        assert position == int(last_logits(model, full)[numbers].argmax())
        checked += 1
    assert checked > 0
    assert checked + sum(item is None for item in scores.rule_positions) == len(texts)


def valid_cells() -> list[list[bool]]:
    return JointDecoder().grid_mask().tolist()


def test_the_scores_do_not_depend_on_how_the_prompts_are_batched() -> None:
    model = tiny_llama(3)
    texts = prompts(6)
    together = scorer(max_rows=6).score(model, texts, [3] * 6)
    alone = scorer(max_rows=1).score(model, texts, [3] * 6)
    assert torch.allclose(together.pair_log_probabilities, alone.pair_log_probabilities, atol=1e-4)
    assert together.rule_positions == alone.rule_positions


def test_the_mode_of_the_model_is_restored() -> None:
    model = tiny_llama().train()
    scorer().score(model, prompts(2))
    assert model.training


def test_a_ruleset_with_more_rules_than_the_vocabulary_has_numbers_is_refused() -> None:
    with pytest.raises(GuardVocabularyError):
        scorer().score(tiny_llama(), prompts(1), [99])
