"""S4 labeling foundations: the judge client with its call cache and budget, and what it is asked.

`labeling` imports `core` and, through their public exports, `rules` and `messages`. `JudgeClient`
is the one path of every judge call (D24): call cache, budget stop, bounded retries and validation
of the answer. `JudgeBackend` is the seam to a judge; `VllmJudgeBackend` is the local vLLM (D6),
and Stage-2 APIs plug in behind the same protocol. `CommandStage` holds what the DVC stage
`messages_commands` does and `PresortStage` what `rules_presort` does (the judge's P(same) for the
pairs of the entailment review queue, D34) and `Stage1Stage`, `DevExportStage` and
`PilotExportStage` what `labeling_stage1`, `labeling_dev_export` and `labeling_pilot_export` do
(the Stage-1 verdict of every pair under the two-step prompt `verdict-v2`: a hit detector per
rule, then a verdict on the rules it flagged; its Stage-2 trigger, the owner's dev draw and the
pilot items, D43); the entry points that wire them are in `banhammer.stages`.
"""

from banhammer.labeling.backend import JudgeBackend
from banhammer.labeling.budget import Budget
from banhammer.labeling.call_cache import CallCache
from banhammer.labeling.command_candidates import CandidateRule
from banhammer.labeling.command_classifier import CommandClassifier
from banhammer.labeling.command_invocation import InvocationStripper, StrippedCommands
from banhammer.labeling.command_manifest import (
    CommandManifest,
    CommandProvenance,
)
from banhammer.labeling.command_prompt import (
    CommandPrompt,
    CommandVerdict,
)
from banhammer.labeling.command_sampler import CommandSampler
from banhammer.labeling.command_stage import CommandStage
from banhammer.labeling.command_store import CommandStore
from banhammer.labeling.constants import (
    API_KEY_VARIABLE,
    COMMAND_CALLS_FILE_NAME,
    COMMAND_FLAGS_FILE_NAME,
    COMMAND_MANIFEST_FILE_NAME,
    COMMAND_PROMPT_VERSION,
    COMMAND_SAMPLE_FILE_NAME,
    COMMAND_SAMPLE_STREAM,
    COMMAND_SYSTEM_PROMPT,
    COMMAND_TEXTS_FILE_NAME,
    COMMAND_USER_TEMPLATE,
    COSINE_BASELINE,
    DEV_DIRECTORY_NAME,
    DEV_DRAW_FILE_NAME,
    DEV_EXPORT_SECTION,
    DEV_IDS_FILE_NAME,
    DEV_ITEMS_FILE_NAME,
    DEV_REPORT_FILE_NAME,
    EXAMPLES_PER_CLASS,
    HIT_HARD_NEGATIVES,
    HIT_RUBRIC,
    JUDGE_SECTION,
    LABELING_SECTION,
    MAX_CITED_RULES,
    MAX_COMPLETION_TOKENS,
    MAX_LOGPROB_TOKENS,
    NLI_BASELINE,
    PAIR_ID_PATTERN,
    PILOT_DEV_IDS_FILE_NAME,
    PILOT_EXPORT_FILE_NAME,
    PILOT_REPORT_FILE_NAME,
    PILOT_SAMPLE_STREAM,
    PILOT_SECTION,
    PILOT_STRATA_FILE_NAME,
    POLICY_SECTION,
    POSITION_BIN_COUNT,
    PRESORT_METRICS_FILE_NAME,
    PRESORT_QUEUE_FILE_NAME,
    PRESORT_SECTION,
    RULE_PAIR_CALLS_FILE_NAME,
    RULE_PAIR_PROMPT_VERSION,
    RULE_PAIR_SYSTEM_PROMPT,
    RULE_PAIR_USER_TEMPLATE,
    SHUFFLE_SEED_MODULUS,
    STAGE1_LABELS_FILE_NAME,
    STAGE1_METRICS_FILE_NAME,
    STAGE1_SECTION,
    STAGE1_SUBSET_STREAM,
    VERDICT_CALLS_FILE_NAME,
    VERDICT_EXAMPLES_FILE_NAME,
    VERDICT_FIELD,
    VERDICT_MAX_COMPLETION_TOKENS,
    VERDICT_PROMPT_VERSION,
    VERDICT_RUBRIC,
    VERDICT_TOP_LOGPROBS,
    AnswerSource,
    Combination,
    CommandClass,
    ConfidenceSource,
    HitLabel,
    RulePairLabel,
)
from banhammer.labeling.dev_draw_file import DevDrawFile
from banhammer.labeling.dev_records import DevReport, DevSource, DevStratum
from banhammer.labeling.dev_sampler import DevDraw, DevSampler
from banhammer.labeling.dev_stage import DevExportStage
from banhammer.labeling.errors import (
    BudgetExceededError,
    CallCacheError,
    CommandFlagsError,
    CommandInputError,
    CommandTextsError,
    DevDrawError,
    InvalidBudgetError,
    InvalidShareError,
    InvalidStreakError,
    JudgeAttemptsExhaustedError,
    JudgeError,
    JudgeRejectedError,
    JudgeResponseError,
    JudgeTransientError,
    JudgeUnavailableError,
    LabelingError,
    PilotDirectoryError,
    Stage1InputError,
    UnscoredShareError,
    VerdictCitationError,
    VerdictExamplesError,
    VerdictLogprobError,
    VerdictPromptError,
)
from banhammer.labeling.hit_answer import HitAnswer, hit_response_schema
from banhammer.labeling.hit_examples import HitExample, derive_hit_examples
from banhammer.labeling.hit_prompt import HitPrompt
from banhammer.labeling.judge_client import (
    JudgeAnswer,
    JudgeClient,
    JudgeUsage,
)
from banhammer.labeling.pair_items import (
    seeded_subset,
    unique_pairs,
    with_message_text,
    with_stripped_commands,
)
from banhammer.labeling.pilot_items import PilotItemBuilder
from banhammer.labeling.pilot_records import (
    PilotClassReport,
    PilotDevId,
    PilotItem,
    PilotReport,
    PilotRule,
    PilotStratum,
)
from banhammer.labeling.pilot_sampler import PilotDraw, PilotSampler
from banhammer.labeling.pilot_stage import PilotExportStage
from banhammer.labeling.pilot_store import PilotStore
from banhammer.labeling.position_bias import (
    PositionBias,
    PositionHistogram,
    measure_position_bias,
)
from banhammer.labeling.presort_item import PresortedItem
from banhammer.labeling.presort_metrics import (
    PopulationMetrics,
    PresortMetrics,
    PresortProvenance,
    RankingQuality,
    ThresholdOutcome,
)
from banhammer.labeling.presort_source import PresortInputs, PresortSource
from banhammer.labeling.presort_stage import PresortStage
from banhammer.labeling.presort_store import PresortStore
from banhammer.labeling.presort_validator import PresortValidator, ScoredDecision
from banhammer.labeling.private_directory import PrivateDirectory
from banhammer.labeling.prompt_settings import PromptSettings
from banhammer.labeling.records import (
    CachedCall,
    CallOutcome,
    GeneratedToken,
    JudgeCompletion,
    JudgeRequest,
    TokenAlternative,
)
from banhammer.labeling.rule_pair_prompt import RulePairPrompt, RulePairVerdict
from banhammer.labeling.rule_pair_scorer import OrderJudgement, PairJudgement, RulePairScorer
from banhammer.labeling.settings import (
    CrisisRuleSettings,
    DevExportSettings,
    JudgeCallSettings,
    JudgeModelSettings,
    LabelingLocationSettings,
    LabelingSettings,
    PilotDirectorySettings,
    PilotSettings,
    PresortSettings,
    Stage1CallSettings,
    Stage1LocationSettings,
    Stage1Settings,
)
from banhammer.labeling.stage1_labeler import Stage1Labeler
from banhammer.labeling.stage1_metrics import (
    Stage1Metrics,
    Stage1Provenance,
    TriggerRate,
    TriggerRates,
    trigger_rates,
)
from banhammer.labeling.stage1_schema import Stage1LabelsSchema
from banhammer.labeling.stage1_stage import Stage1Stage
from banhammer.labeling.stage1_store import Stage1Store
from banhammer.labeling.stage2_trigger import stage2_trigger
from banhammer.labeling.two_step_judge import HitReading, PairOutcome, TwoStepJudge
from banhammer.labeling.two_step_prompt import TwoStepPrompt
from banhammer.labeling.unanswered_guard import UnansweredGuard
from banhammer.labeling.verdict_answer import VerdictAnswer, verdict_answer_model
from banhammer.labeling.verdict_examples import FewShotExample, FewShotExamples, FewShotFile
from banhammer.labeling.verdict_logprobs import LabelReading, read_label_logprobs
from banhammer.labeling.verdict_prompt import ShuffleSeeder, VerdictItem, VerdictPrompt
from banhammer.labeling.verdict_schema import verdict_response_schema
from banhammer.labeling.vllm_backend import VllmJudgeBackend

__all__ = [
    "API_KEY_VARIABLE",
    "COMMAND_CALLS_FILE_NAME",
    "COMMAND_FLAGS_FILE_NAME",
    "COMMAND_MANIFEST_FILE_NAME",
    "COMMAND_PROMPT_VERSION",
    "COMMAND_SAMPLE_FILE_NAME",
    "COMMAND_SAMPLE_STREAM",
    "COMMAND_SYSTEM_PROMPT",
    "COMMAND_TEXTS_FILE_NAME",
    "COMMAND_USER_TEMPLATE",
    "COSINE_BASELINE",
    "DEV_DIRECTORY_NAME",
    "DEV_DRAW_FILE_NAME",
    "DEV_EXPORT_SECTION",
    "DEV_IDS_FILE_NAME",
    "DEV_ITEMS_FILE_NAME",
    "DEV_REPORT_FILE_NAME",
    "EXAMPLES_PER_CLASS",
    "HIT_HARD_NEGATIVES",
    "HIT_RUBRIC",
    "JUDGE_SECTION",
    "LABELING_SECTION",
    "MAX_CITED_RULES",
    "MAX_COMPLETION_TOKENS",
    "MAX_LOGPROB_TOKENS",
    "NLI_BASELINE",
    "PAIR_ID_PATTERN",
    "PILOT_DEV_IDS_FILE_NAME",
    "PILOT_EXPORT_FILE_NAME",
    "PILOT_REPORT_FILE_NAME",
    "PILOT_SAMPLE_STREAM",
    "PILOT_SECTION",
    "PILOT_STRATA_FILE_NAME",
    "POLICY_SECTION",
    "POSITION_BIN_COUNT",
    "PRESORT_METRICS_FILE_NAME",
    "PRESORT_QUEUE_FILE_NAME",
    "PRESORT_SECTION",
    "RULE_PAIR_CALLS_FILE_NAME",
    "RULE_PAIR_PROMPT_VERSION",
    "RULE_PAIR_SYSTEM_PROMPT",
    "RULE_PAIR_USER_TEMPLATE",
    "SHUFFLE_SEED_MODULUS",
    "STAGE1_LABELS_FILE_NAME",
    "STAGE1_METRICS_FILE_NAME",
    "STAGE1_SECTION",
    "STAGE1_SUBSET_STREAM",
    "VERDICT_CALLS_FILE_NAME",
    "VERDICT_EXAMPLES_FILE_NAME",
    "VERDICT_FIELD",
    "VERDICT_MAX_COMPLETION_TOKENS",
    "VERDICT_PROMPT_VERSION",
    "VERDICT_RUBRIC",
    "VERDICT_TOP_LOGPROBS",
    "AnswerSource",
    "Budget",
    "BudgetExceededError",
    "CachedCall",
    "CallCache",
    "CallCacheError",
    "CallOutcome",
    "CandidateRule",
    "Combination",
    "CommandClass",
    "CommandClassifier",
    "CommandFlagsError",
    "CommandInputError",
    "CommandManifest",
    "CommandPrompt",
    "CommandProvenance",
    "CommandSampler",
    "CommandStage",
    "CommandStore",
    "CommandTextsError",
    "CommandVerdict",
    "ConfidenceSource",
    "CrisisRuleSettings",
    "DevDraw",
    "DevDrawError",
    "DevDrawFile",
    "DevExportSettings",
    "DevExportStage",
    "DevReport",
    "DevSampler",
    "DevSource",
    "DevStratum",
    "FewShotExample",
    "FewShotExamples",
    "FewShotFile",
    "GeneratedToken",
    "HitAnswer",
    "HitExample",
    "HitLabel",
    "HitPrompt",
    "HitReading",
    "InvalidBudgetError",
    "InvalidShareError",
    "InvalidStreakError",
    "InvocationStripper",
    "JudgeAnswer",
    "JudgeAttemptsExhaustedError",
    "JudgeBackend",
    "JudgeCallSettings",
    "JudgeClient",
    "JudgeCompletion",
    "JudgeError",
    "JudgeModelSettings",
    "JudgeRejectedError",
    "JudgeRequest",
    "JudgeResponseError",
    "JudgeTransientError",
    "JudgeUnavailableError",
    "JudgeUsage",
    "LabelReading",
    "LabelingError",
    "LabelingLocationSettings",
    "LabelingSettings",
    "OrderJudgement",
    "PairJudgement",
    "PairOutcome",
    "PilotClassReport",
    "PilotDevId",
    "PilotDirectoryError",
    "PilotDirectorySettings",
    "PilotDraw",
    "PilotExportStage",
    "PilotItem",
    "PilotItemBuilder",
    "PilotReport",
    "PilotRule",
    "PilotSampler",
    "PilotSettings",
    "PilotStore",
    "PilotStratum",
    "PopulationMetrics",
    "PositionBias",
    "PositionHistogram",
    "PresortInputs",
    "PresortMetrics",
    "PresortProvenance",
    "PresortSettings",
    "PresortSource",
    "PresortStage",
    "PresortStore",
    "PresortValidator",
    "PresortedItem",
    "PrivateDirectory",
    "PromptSettings",
    "RankingQuality",
    "RulePairLabel",
    "RulePairPrompt",
    "RulePairScorer",
    "RulePairVerdict",
    "ScoredDecision",
    "ShuffleSeeder",
    "Stage1CallSettings",
    "Stage1InputError",
    "Stage1Labeler",
    "Stage1LabelsSchema",
    "Stage1LocationSettings",
    "Stage1Metrics",
    "Stage1Provenance",
    "Stage1Settings",
    "Stage1Stage",
    "Stage1Store",
    "StrippedCommands",
    "ThresholdOutcome",
    "TokenAlternative",
    "TriggerRate",
    "TriggerRates",
    "TwoStepJudge",
    "TwoStepPrompt",
    "UnansweredGuard",
    "UnscoredShareError",
    "VerdictAnswer",
    "VerdictCitationError",
    "VerdictExamplesError",
    "VerdictItem",
    "VerdictLogprobError",
    "VerdictPrompt",
    "VerdictPromptError",
    "VllmJudgeBackend",
    "derive_hit_examples",
    "hit_response_schema",
    "measure_position_bias",
    "read_label_logprobs",
    "seeded_subset",
    "stage2_trigger",
    "trigger_rates",
    "unique_pairs",
    "verdict_answer_model",
    "verdict_response_schema",
    "with_message_text",
    "with_stripped_commands",
]
