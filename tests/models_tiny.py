from pathlib import Path

import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from banhammer.models.settings import (
    BatchingSettings,
    BenchmarkSettings,
    EncoderSpec,
    InputLayoutSettings,
    KeywordSettings,
    LengthProfile,
    LossWeights,
    ModelsSettings,
)

PAD_ID = 1
BOS_ID = 0
EOS_ID = 2
UNKNOWN_ID = 3
WORD_COUNT = 120
FIRST_WORD_ID = 8
HIDDEN_SIZE = 16
SPECIAL_WORDS = ("context", ":", "message", "scope", "exceptions")


def word(index: int) -> str:
    return f"w{index}"


def word_id(index: int) -> int:
    return FIRST_WORD_ID + len(SPECIAL_WORDS) + index


def marker_ids(*words: str) -> list[int]:
    return [FIRST_WORD_ID + SPECIAL_WORDS.index(item) for item in words]


def sentence(*indices: int) -> str:
    return " ".join(word(index) for index in indices)


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<s>": BOS_ID, "<pad>": PAD_ID, "</s>": EOS_ID, "<unk>": UNKNOWN_ID}
    vocab.update({item: FIRST_WORD_ID + position for position, item in enumerate(SPECIAL_WORDS)})
    vocab.update({word(index): word_id(index) for index in range(WORD_COUNT)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))  # noqa: S106
    backend.normalizer = normalizers.Lowercase()
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", BOS_ID), ("</s>", EOS_ID)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",  # noqa: S106
        eos_token="</s>",  # noqa: S106
        pad_token="<pad>",  # noqa: S106
        unk_token="<unk>",  # noqa: S106
    )


def tiny_encoder(dtype: torch.dtype | None = None) -> XLMRobertaModel:
    config = XLMRobertaConfig(
        vocab_size=FIRST_WORD_ID + len(SPECIAL_WORDS) + WORD_COUNT,
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=600,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = XLMRobertaModel(config, add_pooling_layer=False)
    return model if dtype is None else model.to(dtype)


def models_settings(
    violation: float = 1.0, severity: float = 1.0, verdict: float = 1.0
) -> ModelsSettings:
    return ModelsSettings(
        loss=LossWeights(violation=violation, severity=severity, verdict=verdict),
        layout=InputLayoutSettings(max_length=64, context_max_tokens=8),
        batching=BatchingSettings(max_rows=8, chunk_factor=4),
        keywords=KeywordSettings(repeat_fold_min=3, whole_word=True),
        head_dropout=0.0,
    )


def benchmark_settings(
    lengths: LengthProfile, violation_share: float = 0.3, directory: Path = Path("converted")
) -> BenchmarkSettings:
    return BenchmarkSettings(
        output_dir=directory / "out",
        converted_dir=directory,
        encoders=(EncoderSpec(model="org/tiny", revision="a" * 40, attention="sdpa"),),
        steps=3,
        warmup_steps=1,
        messages_per_step=2,
        items_per_message=3,
        learning_rate=0.001,
        dtype="float32",
        autocast_dtype="bfloat16",
        violation_share=violation_share,
        lengths=lengths,
    )
