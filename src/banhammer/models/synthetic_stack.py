"""A tiny random encoder with its own word-level tokenizer, for runs on the CPU with no download.

It stands in for a real encoder in the synthetic cycle (`synthetic_cycle`): the weights are random,
the vocabulary is a hundred made-up words, and nothing it learns means anything. It is the only
place `models` builds a model from a configuration instead of a pinned snapshot.
"""

import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from banhammer.models.loaded_encoder import LoadedEncoder

PAD_ID = 1
BOS_ID = 0
EOS_ID = 2
UNKNOWN_ID = 3
FIRST_WORD_ID = 8
WORD_COUNT = 120
HIDDEN_SIZE = 16
MARKER_WORDS = ("context", ":", "message", "scope", "exceptions")
MAX_POSITIONS = 600
SPECIAL_IDS = frozenset({BOS_ID, PAD_ID, EOS_ID, UNKNOWN_ID})


class SyntheticStack:
    """A word-level tokenizer and a one-layer XLM-RoBERTa with random weights.

    The vocabulary holds the special tokens, the markers of the input layout (doc 4.5) and the
    words `w0` to `w119`; `words()` lists the last, which synthetic data is written in.
    """

    def __init__(self) -> None:
        """Build the vocabulary shared by the tokenizer and the encoder's embedding table."""
        self._words = tuple(f"w{index}" for index in range(WORD_COUNT))
        vocab = {"<s>": BOS_ID, "<pad>": PAD_ID, "</s>": EOS_ID, "<unk>": UNKNOWN_ID}
        vocab.update({marker: FIRST_WORD_ID + index for index, marker in enumerate(MARKER_WORDS)})
        first_word = FIRST_WORD_ID + len(MARKER_WORDS)
        vocab.update({word: first_word + index for index, word in enumerate(self._words)})
        self._vocab = vocab

    def words(self) -> tuple[str, ...]:
        """The words of the synthetic vocabulary, in id order."""
        return self._words

    def tokenizer(self) -> PreTrainedTokenizerFast:
        """The fast tokenizer: lowercase, split on whitespace and punctuation, XLM-R templates."""
        backend = Tokenizer(models.WordLevel(self._vocab, unk_token="<unk>"))  # noqa: S106
        backend.normalizer = normalizers.Lowercase()
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single="<s> $A </s>",
            pair="<s> $A </s> </s> $B </s>",
            special_tokens=[("<s>", BOS_ID), ("</s>", EOS_ID)],
        )
        # https://huggingface.co/docs/transformers/main_classes/tokenizer: untyped constructor
        return PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
            tokenizer_object=backend,
            bos_token="<s>",  # noqa: S106
            eos_token="</s>",  # noqa: S106
            pad_token="<pad>",  # noqa: S106
            unk_token="<unk>",  # noqa: S106
        )

    def encoder(self) -> LoadedEncoder:
        """A new encoder with random weights from the current torch seed."""
        config = XLMRobertaConfig(
            vocab_size=FIRST_WORD_ID + len(MARKER_WORDS) + WORD_COUNT,
            hidden_size=HIDDEN_SIZE,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=2 * HIDDEN_SIZE,
            max_position_embeddings=MAX_POSITIONS,
            pad_token_id=PAD_ID,
            bos_token_id=BOS_ID,
            eos_token_id=EOS_ID,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        module: torch.nn.Module = XLMRobertaModel(config, add_pooling_layer=False)
        return LoadedEncoder(
            model_id="synthetic/tiny",
            module=module,
            hidden_size=HIDDEN_SIZE,
            vocab_size=config.vocab_size,
            pad_token_id=PAD_ID,
            attention="sdpa",
            special_token_ids=SPECIAL_IDS,
            start_token_id=BOS_ID,
            end_token_id=EOS_ID,
        )
