"""Loading an encoder from a pinned, safetensors-only snapshot (D26, H16)."""

from pathlib import Path

from transformers import AutoModel, AutoTokenizer, PretrainedConfig, PreTrainedTokenizerFast

from banhammer.core.model_snapshot import download_snapshot, verify_snapshot
from banhammer.core.pickle_weights import PickleWeightsConverter
from banhammer.models.constants import (
    END_TOKEN_ATTRIBUTES,
    SPECIAL_TOKEN_ID_ATTRIBUTES,
    START_TOKEN_ATTRIBUTES,
)
from banhammer.models.errors import (
    MissingPadTokenError,
    NotFastTokenizerError,
    UnpinnedEncoderError,
)
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.settings import BenchmarkSettings, EncoderSpec


class EncoderLoader:
    """Downloads an encoder at its pinned commit and loads it with the attention and dtype set.

    The load is offline, from safetensors, without remote code (H16). An encoder that publishes
    only a pickle is first converted to a local safetensors snapshot by the injected converter.
    """

    def __init__(self, settings: BenchmarkSettings, converter: PickleWeightsConverter) -> None:
        """Take the dtype and attention from the benchmark settings, and the pickle converter."""
        self._settings = settings
        self._converter = converter

    def snapshot(self, spec: EncoderSpec) -> Path:
        """The local directory of the snapshot of `spec`, downloaded or converted if need be.

        Raises:
            UnpinnedEncoderError: The revision of `spec` is the placeholder.
            ModelSnapshotError: The download fails or the snapshot holds a file that is not
                safetensors, JSON or text; for a pickle-only encoder also an unrecorded or wrong
                sha256, or a file that is not a flat dict of tensors.
        """
        if not spec.is_pinned:
            message = f"{spec.model} has no pinned revision in params.yaml yet"
            raise UnpinnedEncoderError(message)
        return (
            self._converter.prepare(spec.model, spec.revision)
            if self._converter.handles(spec.model)
            else download_snapshot(spec.model, spec.revision)
        )

    def load(self, spec: EncoderSpec) -> LoadedEncoder:
        """Fetch the snapshot of `spec` and load it.

        Raises:
            UnpinnedEncoderError: The revision of `spec` is the placeholder.
            ModelSnapshotError: As for `snapshot`.
        """
        return self.load_snapshot(self.snapshot(spec), spec.model, spec.attention)

    @staticmethod
    def load_tokenizer(snapshot: Path) -> PreTrainedTokenizerFast:
        """The fast tokenizer stored in the local directory `snapshot`, never from the network.

        Raises:
            ModelSnapshotError: `snapshot` holds a file outside the allowed patterns (checked
                before anything is read, as for the model).
            NotFastTokenizerError: The snapshot has no `tokenizer.json`, so only a slow
                tokenizer could be built, which `InputBuilder` cannot use.
        """
        verify_snapshot(snapshot)
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, use_fast=True, trust_remote_code=False, local_files_only=True
        )
        if not isinstance(tokenizer, PreTrainedTokenizerFast):
            message = f"{snapshot.name}: the snapshot does not give a fast tokenizer"
            raise NotFastTokenizerError(message)
        return tokenizer

    def load_snapshot(self, snapshot: Path, model_id: str, attention: str) -> LoadedEncoder:
        """Load the model stored in the local directory `snapshot` with `attention`.

        Raises:
            ModelSnapshotError: `snapshot` holds a file outside the allowed patterns.
            MissingPadTokenError: The model configuration has no padding token id.
        """
        verify_snapshot(snapshot)
        module = AutoModel.from_pretrained(
            snapshot,
            dtype=self._settings.torch_dtype,
            attn_implementation=attention,
            trust_remote_code=False,
            local_files_only=True,
            use_safetensors=True,
        )
        config = module.config
        if config.pad_token_id is None:
            message = f"{model_id} has no padding token id in its configuration"
            raise MissingPadTokenError(message)
        return LoadedEncoder(
            model_id=model_id,
            module=module,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            pad_token_id=config.pad_token_id,
            attention=attention,
            special_token_ids=_special_token_ids(config),
            start_token_id=_first_present(config, START_TOKEN_ATTRIBUTES, config.pad_token_id),
            end_token_id=_first_present(config, END_TOKEN_ATTRIBUTES, config.pad_token_id),
        )


def _special_token_ids(config: PretrainedConfig) -> frozenset[int]:
    ids = (getattr(config, name, None) for name in SPECIAL_TOKEN_ID_ATTRIBUTES)
    return frozenset(token for token in ids if token is not None)


def _first_present(config: PretrainedConfig, names: tuple[str, ...], fallback: int) -> int:
    present = (getattr(config, name, None) for name in names)
    return next((token for token in present if token is not None), fallback)
