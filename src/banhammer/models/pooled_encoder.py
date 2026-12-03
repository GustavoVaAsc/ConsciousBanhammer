"""The shared encoder of the classifier and the flat baseline, read at its first token."""

from torch import Tensor, nn


class PooledEncoder(nn.Module):
    """Runs an injected Hugging Face encoder and returns the hidden state of its first token.

    The first token is `<s>` for XLM-R and `[CLS]` for the others. The encoder is any module
    that takes `input_ids` and `attention_mask` and returns an object with `last_hidden_state`,
    which a Hugging Face `AutoModel` does and a test double can.
    """

    def __init__(self, encoder: nn.Module) -> None:
        """Take the encoder, already loaded; no download happens here."""
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """One vector per row, of shape `(rows, hidden_size)`."""
        hidden: Tensor = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        return hidden[:, 0]
