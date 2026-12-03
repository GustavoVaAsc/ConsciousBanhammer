"""S4 labeling foundations: the judge client with its call cache and budget, and what it is asked.

`labeling` imports `core` and, through its public exports, `rules`. `JudgeClient` is the one path
of every judge call (D24): call cache, budget stop, bounded retries and validation of the answer.
`JudgeBackend` is the seam to a judge; `VllmJudgeBackend` is the local vLLM (D6), and Stage-2 APIs
plug in behind the same protocol. `CommandStage` holds what the DVC stage `messages_commands` does
and `PresortStage` what `rules_presort` does (the judge's P(same) for the pairs of the entailment
review queue, D34); the entry points that wire them are in `banhammer.stages`.
"""

from banhammer.labeling.backend import JudgeBackend
from banhammer.labeling.budget import Budget
from banhammer.labeling.call_cache import CallCache
from banhammer.labeling.command_candidates import CandidateRule
from banhammer.labeling.command_classifier import CommandClassifier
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
    COMMAND_USER_TEMPLATE,
    COSINE_BASELINE,
    JUDGE_SECTION,
    LABELING_SECTION,
    NLI_BASELINE,
    PRESORT_METRICS_FILE_NAME,
    PRESORT_QUEUE_FILE_NAME,
    PRESORT_SECTION,
    RULE_PAIR_CALLS_FILE_NAME,
    RULE_PAIR_PROMPT_VERSION,
    RULE_PAIR_SYSTEM_PROMPT,
    RULE_PAIR_USER_TEMPLATE,
    VERDICT_FIELD,
    VERDICT_TOP_LOGPROBS,
    AnswerSource,
    Combination,
    CommandClass,
    RulePairLabel,
)
from banhammer.labeling.errors import (
    BudgetExceededError,
    CallCacheError,
    CommandFlagsError,
    CommandInputError,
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
    UnscoredShareError,
    VerdictLogprobError,
)
from banhammer.labeling.judge_client import (
    JudgeAnswer,
    JudgeClient,
    JudgeUsage,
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
    JudgeCallSettings,
    JudgeModelSettings,
    LabelingLocationSettings,
    LabelingSettings,
    PresortSettings,
)
from banhammer.labeling.verdict_logprobs import LabelReading, read_label_logprobs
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
    "COMMAND_USER_TEMPLATE",
    "COSINE_BASELINE",
    "JUDGE_SECTION",
    "LABELING_SECTION",
    "NLI_BASELINE",
    "PRESORT_METRICS_FILE_NAME",
    "PRESORT_QUEUE_FILE_NAME",
    "PRESORT_SECTION",
    "RULE_PAIR_CALLS_FILE_NAME",
    "RULE_PAIR_PROMPT_VERSION",
    "RULE_PAIR_SYSTEM_PROMPT",
    "RULE_PAIR_USER_TEMPLATE",
    "VERDICT_FIELD",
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
    "CommandVerdict",
    "GeneratedToken",
    "InvalidBudgetError",
    "InvalidShareError",
    "InvalidStreakError",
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
    "PopulationMetrics",
    "PresortInputs",
    "PresortMetrics",
    "PresortProvenance",
    "PresortSettings",
    "PresortSource",
    "PresortStage",
    "PresortStore",
    "PresortValidator",
    "PresortedItem",
    "RankingQuality",
    "RulePairLabel",
    "RulePairPrompt",
    "RulePairScorer",
    "RulePairVerdict",
    "ScoredDecision",
    "ThresholdOutcome",
    "TokenAlternative",
    "UnscoredShareError",
    "VerdictLogprobError",
    "VllmJudgeBackend",
    "read_label_logprobs",
]
