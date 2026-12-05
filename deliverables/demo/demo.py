"""Demo: classify one message against a ruleset with the trained rule-conditioned model.

Run from the repository (worktree) root so `params.yaml` and `data/` resolve:
    uv run python <path>/demo.py [--message "..."] [--parent "..."] [--ruleset file.yaml]
Without --message it starts a live mode: the model loads once and you type messages.
"""

import argparse
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from banhammer.core.constants import Verdict  # noqa: E402
from banhammer.core.device import select_device  # noqa: E402
from banhammer.core.pickle_weights import PickleWeightsConverter  # noqa: E402
from banhammer.core.settings import StageParams  # noqa: E402
from banhammer.models.batching import LengthGroupedBatcher, PaddingCollator  # noqa: E402
from banhammer.models.checkpoints import CheckpointStore  # noqa: E402
from banhammer.models.classifier import RuleConditionedClassifier  # noqa: E402
from banhammer.models.encoder_loader import EncoderLoader  # noqa: E402
from banhammer.models.guard_adapter import AdapterStore  # noqa: E402
from banhammer.models.guard_input_builder import GuardInputBuilder  # noqa: E402
from banhammer.models.guard_model import GuardModelFactory  # noqa: E402
from banhammer.models.guard_parts import GuardParts, GuardRunSettings  # noqa: E402
from banhammer.models.guard_settings import LlamaGuardSettings  # noqa: E402
from banhammer.models.guard_vocabulary import GuardVocabulary  # noqa: E402
from banhammer.models.input_builder import InputBuilder  # noqa: E402
from banhammer.models.joint_decoder import JointDecoder  # noqa: E402
from banhammer.models.records import MessageText, RuleItem  # noqa: E402
from banhammer.models.training_records import RuleEntry, RulesetDefinition, TrainingExample  # noqa: E402
from banhammer.models.scoring import ScoreCollector  # noqa: E402
from banhammer.models.settings import BenchmarkSettings, ModelsSettings, TrainingSettings  # noqa: E402
from banhammer.core.model_snapshot import download_snapshot  # noqa: E402
from banhammer.models.temperature import Calibration, TemperatureScaler  # noqa: E402
from banhammer.policy import PolicyCase, PolicyEngine, PolicySettings, ViolationHistory  # noqa: E402
from banhammer.rules import RuleCorpusLoader, RuleRecord, Ruleset  # noqa: E402

HERE = Path(__file__).resolve().parent
ENCODER_SLUG = "FacebookAI--xlm-roberta-base"
ENCODER_MODEL = "FacebookAI/xlm-roberta-base"


class Params(StageParams):
    """The params.yaml sections the demo reads."""

    models: ModelsSettings
    benchmark: BenchmarkSettings
    training: TrainingSettings
    policy: PolicySettings
    llama_guard: LlamaGuardSettings


@dataclass
class Backend:
    """A loaded model: how to score rules, the settings, the device, and its display name."""

    name: str
    params: Params
    device: torch.device
    score: Callable[[tuple[RuleRecord, ...], MessageText, float], tuple]
    per_rule: bool
    temperature: float


def find_checkpoint_dir(params: Params, given: Path | None) -> Path:
    """The given directory, else the all-data model, else fold 1, in training output or weights/."""
    if given is not None:
        return given
    bases = (
        params.training.output_dir / ENCODER_SLUG / "rule_conditioned",
        HERE.parent / "weights" / "xlm-roberta-base" / "rule_conditioned",
    )
    for base in bases:
        for name in ("all", "fold_1"):
            if (base / name / "calibration.json").exists():
                return base / name
    raise SystemExit(
        "no checkpoint found under " + " or ".join(str(b) for b in bases)
        + "; pass --checkpoint-dir <weights>/xlm-roberta-base/rule_conditioned/all"
    )


def score(
    ruleset_rules: tuple[RuleRecord, ...],
    message: MessageText,
    parts: tuple[InputBuilder, RuleConditionedClassifier, Params, torch.device],
    temperature: float,
):
    """Score `message` against `ruleset_rules`: decoded verdict, severity, probabilities, cited slot."""
    builder, model, params, device = parts
    items = [RuleItem(text=r.text, scope=r.scope, exceptions=r.exceptions) for r in ruleset_rules]
    encoded = builder.encode(message, items)
    collector = ScoreCollector(
        LengthGroupedBatcher(params.models.batching),
        PaddingCollator(builder.pad_token_id),
        device,
        params.training.torch_autocast_dtype,
    )
    scores = collector.collect(model, [encoded])
    decision = JointDecoder().decode(
        F.log_softmax(TemperatureScaler.apply(scores.verdict_logits, temperature), dim=-1),
        TemperatureScaler.apply_severity(scores.severity_log_probabilities, temperature),
    )
    probabilities = decision.verdict_probabilities[0]
    probabilities = probabilities / probabilities.sum()
    slot = int(scores.citation_slots[0])
    return Verdict(f"V{int(decision.verdicts[0])}"), int(decision.severities[0]), probabilities, slot


LIVE_HELP = """Live mode. Type a message and press Enter. Commands:
  :padre <texto>   context message for the next message (:padre alone clears it)
  :reglas <file>   switch to another ruleset YAML
  :reset           forget this user's previous violations
  :salir           quit (Ctrl-D also works)"""
MAX_LIVE_TURNS = 10_000


def load_parts(params: Params, checkpoint_dir: Path):
    """Load the encoder, the tokenizer and the trained checkpoint once."""
    spec = next(e for e in params.benchmark.encoders if e.model == ENCODER_MODEL)
    device = select_device()
    loader = EncoderLoader(params.benchmark, PickleWeightsConverter(params.benchmark.converted_dir))
    snapshot = loader.snapshot(spec)
    loaded = loader.load_snapshot(snapshot, spec.model, spec.attention)
    builder = InputBuilder(loader.load_tokenizer(snapshot), params.models.layout)
    model = RuleConditionedClassifier(
        loaded.module, loaded.hidden_size, params.models, device, params.training.torch_dtype
    )
    CheckpointStore().load(model, checkpoint_dir / "checkpoint.safetensors")
    return builder, model, params, device


def load_xlmr(params: Params, checkpoint_dir: Path) -> Backend:
    """The XLM-R rule-conditioned backend."""
    parts = load_parts(params, checkpoint_dir)
    calibration = Calibration.model_validate_json(
        (checkpoint_dir / "calibration.json").read_text(encoding="utf-8")
    )
    return Backend(
        name=checkpoint_dir.name,
        params=params,
        device=parts[3],
        score=lambda rules, message, temperature: score(rules, message, parts, temperature),
        per_rule=True,
        temperature=calibration.temperature,
    )


def find_guard_dir(given: Path | None) -> Path:
    """The given directory, else the fold-2 adapter under weights/."""
    candidates = (
        [given]
        if given
        else [
            HERE.parent / "weights" / "llama-guard-3-8b-qlora" / "fold_2",
            Path.home() / "ConsciousBanhammer/deliverables/weights/llama-guard-3-8b-qlora/fold_2",
        ]
    )
    for directory in candidates:
        if (directory / "adapter" / "adapter_model.safetensors").exists():
            return directory
    raise SystemExit("no Llama Guard adapter under " + " or ".join(map(str, candidates)))


def load_guard(params: Params, guard_dir: Path) -> Backend:
    """Load the 4-bit Llama Guard 3 base plus the fold adapter once, as the fold runner scores."""
    guard = params.llama_guard
    calibration = Calibration.model_validate_json(
        (guard_dir / "calibration.json").read_text(encoding="utf-8")
    )
    snapshot = download_snapshot(guard.model.model, guard.model.revision)
    tokenizer = EncoderLoader.load_tokenizer(snapshot)
    vocabulary = GuardVocabulary.read(tokenizer, 20)
    builder = GuardInputBuilder(tokenizer, vocabulary, guard.max_length, guard.context_max_tokens)
    device = select_device()
    model = GuardModelFactory(guard, snapshot)()
    AdapterStore(guard_dir / "adapter").load(model)
    run = GuardRunSettings(guard, params.training, 0)  # type: ignore[arg-type]
    scorer = GuardParts(run, builder, device).scorer()

    def guard_score(rules, message, temperature):
        entries = tuple(
            RuleEntry(rule_id=r.rule_id, item=RuleItem(text=r.text, scope=r.scope, exceptions=r.exceptions))
            for r in rules
        )
        definition = RulesetDefinition(ruleset_id="demo", rules=entries)
        example = TrainingExample.model_construct(message=message)
        prompt = builder.prompt(
            example, definition, with_context=True, reserve=builder.scoring_reserve
        )
        scores = scorer.score(model, [prompt.ids], [len(rules)])
        decision = JointDecoder().decode_pairs(
            TemperatureScaler.apply(scores.pair_log_probabilities, temperature)
        )
        slot = scores.rule_positions[0] or 0
        return (
            Verdict(f"V{int(decision.verdicts[0])}"),
            int(decision.severities[0]),
            decision.verdict_probabilities[0],
            slot,
        )

    return Backend(
        name=f"llama-guard {guard_dir.name}",
        params=params,
        device=device,
        score=guard_score,
        per_rule=False,
        temperature=calibration.temperature,
    )


def classify(ruleset: Ruleset, message: MessageText, backend: Backend, temperature: float, prior: int):
    """Print per-rule and overall results; return the overall verdict."""
    params = backend.params
    print(f"ruleset: {ruleset.ruleset_id} ({len(ruleset.rules)} rules)")
    started = time.monotonic()
    if backend.per_rule:
        print("\nPer rule (the message scored against that rule alone):")
        for rule in ruleset.rules:
            verdict, severity, _, _ = backend.score((rule,), message, temperature)
            print(f"  {rule.rule_id}: {verdict.value} severity {severity}  | {rule.text}")
    else:
        print("\nPer-rule scoring is skipped for Llama Guard (it scores the whole ruleset at once).")

    verdict, severity, probabilities, slot = backend.score(ruleset.rules, message, temperature)
    cited = ruleset.rules[slot] if verdict is not Verdict.V0 else None
    engine = PolicyEngine.from_settings(params.policy, [ruleset])
    decision = engine.decide(
        PolicyCase(
            verdict=verdict,
            severity=severity,
            rule=cited,
            history=ViolationHistory(prior_violations=prior),
        )
    )
    print("\nOverall (message scored against the whole ruleset):")
    print(f"  verdict: {verdict.value}   severity: {severity}")
    print(f"  cited rule: {cited.rule_id + ' - ' + cited.text if cited else 'none'}")
    print("  P(verdict): " + "  ".join(f"V{i}={p:.3f}" for i, p in enumerate(probabilities.tolist())))
    duration = f" for {decision.duration}" if decision.duration else ""
    print(
        f"  sanction ({prior} prior violations): {decision.action.value}{duration}"
        f" [{decision.basis.value}]"
    )
    print(f"  ({time.monotonic() - started:.2f} s)")
    return verdict


def load_ruleset(path: Path) -> Ruleset | None:
    """Load a ruleset YAML, or report why it could not be loaded."""
    try:
        return RuleCorpusLoader().load_ruleset(path)
    except Exception as error:  # noqa: BLE001
        print(f"could not load {path}: {type(error).__name__}: {error}")
        return None


def live(ruleset: Ruleset, backend: Backend, temperature: float) -> None:
    """Read messages from the keyboard until :salir or Ctrl-D."""
    print(LIVE_HELP)
    parent: str | None = None
    prior = 0
    for _ in range(MAX_LIVE_TURNS):
        try:
            line = input(f"\n[{ruleset.ruleset_id}{' | padre' if parent else ''}] mensaje> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        command, argument = (line.split(maxsplit=1) + [""])[:2]
        command = command.lower()
        if command == ":salir":
            return
        if command == ":padre":
            parent = argument.strip() or None
            print(f"padre: {parent or 'none'}")
            continue
        if command == ":reglas":
            loaded = load_ruleset(Path(argument.strip()).expanduser())
            if loaded is not None:
                ruleset, prior = loaded, 0
                print(f"ruleset: {ruleset.ruleset_id} ({len(ruleset.rules)} rules); history reset")
            continue
        if command == ":reset":
            prior = 0
            print("history reset")
            continue
        try:
            verdict = classify(ruleset, MessageText(text=line, parent=parent), backend, temperature, prior)
        except KeyboardInterrupt:
            print("\ninterrupted")
            continue
        if verdict is not Verdict.V0:
            prior += 1
        parent = None


def main() -> None:
    """Parse arguments, load the model once, classify one message or run live."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", default=None, help="omit it to start the live mode")
    parser.add_argument("--parent", default=None)
    parser.add_argument("--ruleset", type=Path, default=HERE / "example_ruleset.yaml")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--model", choices=("xlm-r", "llama-guard"), default="xlm-r")
    args = parser.parse_args()
    if args.message is not None and not args.message.strip():
        raise SystemExit("--message must not be empty")

    params = Params.load(Path("params.yaml"))
    ruleset: Ruleset = RuleCorpusLoader().load_ruleset(args.ruleset)
    started = time.monotonic()
    if args.model == "llama-guard":
        backend = load_guard(params, find_guard_dir(args.checkpoint_dir))
    else:
        backend = load_xlmr(params, find_checkpoint_dir(params, args.checkpoint_dir))
    temperature = backend.temperature
    print(f"model: {backend.name} (T={temperature:.3f}), device: {backend.device}")
    print(f"load time: {time.monotonic() - started:.1f} s")

    if args.message is None:
        live(ruleset, backend, temperature)
        return
    classify(ruleset, MessageText(text=args.message, parent=args.parent or None), backend, temperature, 0)


if __name__ == "__main__":
    main()
