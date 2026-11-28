"""DVC stage `rules_canonicalize`: cluster the rules and write the clusters and saturation curve.

Functional module: entry point of a DVC stage, run as
`python -m banhammer.stages.rules_canonicalize`.
"""

from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.embeddings import EmbedderSettings, SentenceTransformerEmbedder
from banhammer.rules import (
    Canonicalizer,
    CanonicalizeSettings,
    CanonicalizeStage,
    ReviewFiles,
    RulesStore,
)


class Params(StageParams):
    """The `params.yaml` sections `rules_canonicalize` reads."""

    core: SeedSettings
    embedder: EmbedderSettings
    rules: CanonicalizeSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    embedder = SentenceTransformerEmbedder.from_hub(
        params.embedder, seed_and_select_device(params.core)
    )
    CanonicalizeStage(
        RulesStore(params.rules.output_dir),
        Canonicalizer(embedder, params.rules),
        ReviewFiles(params.rules.review_dir),
    ).run()


if __name__ == "__main__":
    main()
