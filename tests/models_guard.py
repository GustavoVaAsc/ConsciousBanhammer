from pathlib import Path

import numpy as np
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME, Language, Verdict
from banhammer.models.constants import ExampleRole
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_parts import GuardRunSettings
from banhammer.models.guard_settings import LlamaGuardSettings, TrainingSplitSettings
from banhammer.models.guard_trainer import GuardTrainingExample
from banhammer.models.guard_vocabulary import GuardVocabulary
from banhammer.models.records import MessageText, RuleItem
from banhammer.models.run_record import RunRecord
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.training_records import (
    EvaluationAttributes,
    RuleEntry,
    RulesetDefinition,
    TrainingData,
    TrainingExample,
)
from guard_tiny import WORD_COUNT, llama_tokenizer, word

MAX_RULES = 8
MAX_LENGTH = 400
CONTEXT_TOKENS = 6


def sentence(*indices: int) -> str:
    return " ".join(word(index) for index in indices)


def ruleset(ruleset_id: str = "demo", rules: int = 3, first_word: int = 0) -> RulesetDefinition:
    return RulesetDefinition(
        ruleset_id=ruleset_id,
        rules=tuple(
            RuleEntry(
                rule_id=f"{ruleset_id}-{position}",
                item=RuleItem(
                    text=sentence(first_word + position, first_word + position + 1),
                    scope=sentence(first_word + 9) if position == 0 else None,
                    exceptions=sentence(first_word + 10) if position == 1 else None,
                ),
            )
            for position in range(rules)
        ),
    )


def example(
    text: str = "",
    parent: str | None = None,
    label: tuple[Verdict, int] = (Verdict.V0, 0),
    rule_positions: tuple[int, ...] = (),
    ruleset_id: str = "demo",
) -> TrainingExample:
    return TrainingExample(
        pair_id="p1",
        ruleset_id=ruleset_id,
        fold=1,
        role=ExampleRole.TEST,
        ruleset_heldout=False,
        message=MessageText(text=text or sentence(40, 41, 42), parent=parent),
        verdict=label[0],
        severity=label[1],
        rule_ids=tuple(f"{ruleset_id}-{position}" for position in rule_positions),
        attributes=EvaluationAttributes(channel_id="c1", language=Language.EN, platform="demo"),
    )


def vocabulary() -> GuardVocabulary:
    return GuardVocabulary.read(llama_tokenizer(), MAX_RULES)


def builder(
    max_length: int = MAX_LENGTH, context_tokens: int = CONTEXT_TOKENS
) -> GuardInputBuilder:
    return GuardInputBuilder(llama_tokenizer(), vocabulary(), max_length, context_tokens)


def training_example(
    guard: GuardInputBuilder | None = None, verdict: Verdict = Verdict.V1, severity: int = 1
) -> GuardTrainingExample:
    guard = guard or builder()
    item = example(label=(verdict, severity), rule_positions=() if verdict is Verdict.V0 else (1,))
    answer = guard.answer(item, ruleset())
    prompt = guard.prompt(item, ruleset(), with_context=False, reserve=len(answer))
    ids = (*prompt.ids, *answer)
    return GuardTrainingExample(ids, ids, len(answer), 1.0)


REPOSITORY = Path(__file__).resolve().parents[1]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))


def guard_settings(**changes: object) -> LlamaGuardSettings:
    small: dict[str, object] = {
        "max_length": 700,
        "context_max_tokens": CONTEXT_TOKENS,
        "batching": {"max_rows": 2, "chunk_factor": 2},
        "eval_max_rows": 4,
        "lora": {"rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        "quantization": {"quant_type": "nf4", "double_quant": True, "compute_dtype": "float32"},
        "training": {
            **PARAMS["llama_guard"]["training"],
            "learning_rate": 0.02,
            "warmup_steps": 0,
            "max_epochs": 2,
            "accumulation_batches": 2,
            "patience": 2,
            "gradient_checkpointing": False,
        },
    }
    return LlamaGuardSettings.model_validate(PARAMS["llama_guard"] | small | changes)


def split_settings() -> TrainingSplitSettings:
    return TrainingSplitSettings.model_validate(
        {
            **PARAMS["training"],
            "min_calibration_rows": 1,
            "validation": {"ruleset_share": 0.34, "channel_share": 0.34},
        }
    )


def run_settings(record: RunRecord | None = None, **changes: object) -> GuardRunSettings:
    return GuardRunSettings(guard_settings(**changes), split_settings(), 7, record or RunRecord())


def synthetic_data(seed: int = 0) -> TrainingData:
    words = tuple(word(index) for index in range(WORD_COUNT))
    return SyntheticTrainingData(words, np.random.default_rng(seed)).build(
        SyntheticSpec(n_rulesets=6, messages_per_ruleset=30)
    )
