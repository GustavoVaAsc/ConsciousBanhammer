"""DVC stage `rules_atomize`: validate the curated ruleset files and write the rules artifacts.

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.rules_atomize`.
"""

from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.rules import AtomizeSettings, AtomizeStage, RuleCorpusLoader, RulesStore


class Params(StageParams):
    """The `params.yaml` sections `rules_atomize` reads."""

    rules: AtomizeSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    rules = start_stage(Params).rules
    AtomizeStage(RuleCorpusLoader(), RulesStore(rules.output_dir)).run(rules.rulesets_dir)


if __name__ == "__main__":
    main()
