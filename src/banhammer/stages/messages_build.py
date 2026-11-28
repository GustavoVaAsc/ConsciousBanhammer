"""DVC stage `messages_build`: sample, identify languages, group duplicates, write the messages.

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.messages_build`.
"""

from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.embeddings import EmbedderSettings, SentenceTransformerEmbedder
from banhammer.messages import (
    BuildSettings,
    BuildStage,
    LinguaLanguageDetector,
    MessagePoolBuilder,
    MessageStore,
    Provenance,
)


class Params(StageParams):
    """The `params.yaml` sections `messages_build` reads."""

    core: SeedSettings
    embedder: EmbedderSettings
    messages: BuildSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    device = seed_and_select_device(params.core)
    builder = MessagePoolBuilder.assemble(
        Provenance(params.core.seed, params.messages, params.embedder),
        SentenceTransformerEmbedder.from_hub(params.embedder, device),
        LinguaLanguageDetector(params.messages.language.detector_languages),
        device,
    )
    BuildStage(MessageStore(params.messages.output_dir), builder).run()


if __name__ == "__main__":
    main()
