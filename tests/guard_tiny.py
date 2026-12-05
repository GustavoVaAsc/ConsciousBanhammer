import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

BEGIN_ID = 0
START_HEADER_ID = 1
END_HEADER_ID = 2
EOT_ID = 3
UNKNOWN_ID = 4
FIRST_FREE_ID = 5
NUMBER_COUNT = 100
WORD_COUNT = 150
LETTERS = ("R", "user", "assistant")
PUNCTUATION = ("\n", ",", ":", '"', "<", ">", "\\", ".", "-", "{", "}", "[", "]", "!", "?", " ")
HIDDEN_SIZE = 32
LAYERS = 2
HEADS = 4
MAX_POSITIONS = 4096
PIECES = r"\p{N}{1,3}|\p{L}+|[^\p{L}\p{N}\s]|\n"


def word(index: int) -> str:
    return "w" + "".join(chr(ord("a") + int(digit, 26) % 26) for digit in f"{index:02d}")


def vocabulary() -> dict[str, int]:
    tokens = [
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<unk>",
        *(str(number) for number in range(NUMBER_COUNT)),
        *(f"{number:02d}" for number in range(10)),
        *LETTERS,
        *PUNCTUATION,
        *(word(index) for index in range(WORD_COUNT)),
    ]
    return {token: position for position, token in enumerate(dict.fromkeys(tokens))}


def llama_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel(vocabulary(), unk_token="<unk>"))  # noqa: S106
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(PIECES), behavior="removed", invert=True)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|begin_of_text|>",  # noqa: S106
        eos_token="<|eot_id|>",  # noqa: S106
        unk_token="<unk>",  # noqa: S106
    )


def tiny_llama(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(vocabulary()),
        hidden_size=HIDDEN_SIZE,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        max_position_embeddings=MAX_POSITIONS,
        bos_token_id=BEGIN_ID,
        eos_token_id=EOT_ID,
        pad_token_id=EOT_ID,
        attention_dropout=0.0,
    )
    return LlamaForCausalLM(config)
