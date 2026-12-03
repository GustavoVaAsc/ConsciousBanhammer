"""An encoder module together with the sizes the heads and the synthetic inputs need."""

from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class LoadedEncoder:
    """An encoder module, the attention it was loaded with and what synthetic inputs need.

    `special_token_ids` are the ids of the configuration (padding, start, end, mask, unknown),
    which synthetic content never uses; `start_token_id` and `end_token_id` open and close an
    input.
    """

    model_id: str
    module: nn.Module
    hidden_size: int
    vocab_size: int
    pad_token_id: int
    attention: str
    special_token_ids: frozenset[int]
    start_token_id: int
    end_token_id: int
