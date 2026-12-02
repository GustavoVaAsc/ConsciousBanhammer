"""S4 labeling foundations: the judge client with its call cache and budget, and the command filter.

`labeling` imports only `core`. `JudgeClient` is the one path of every judge call (D24): call
cache, budget stop, bounded retries and validation of the answer. `JudgeBackend` is the seam to
a judge; `VllmJudgeBackend` is the local vLLM (D6), and Stage-2 APIs plug in behind the same
protocol. `CommandStage` holds what the DVC stage `messages_commands` does; the entry point that
wires it is in `banhammer.stages`.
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
    JUDGE_SECTION,
    LABELING_SECTION,
    AnswerSource,
    CommandClass,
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
)
from banhammer.labeling.judge_client import (
    JudgeAnswer,
    JudgeClient,
    JudgeUsage,
)
from banhammer.labeling.records import (
    CachedCall,
    CallOutcome,
    JudgeCompletion,
    JudgeRequest,
)
from banhammer.labeling.settings import (
    JudgeModelSettings,
    LabelingLocationSettings,
    LabelingSettings,
)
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
    "JUDGE_SECTION",
    "LABELING_SECTION",
    "AnswerSource",
    "Budget",
    "BudgetExceededError",
    "CachedCall",
    "CallCache",
    "CallCacheError",
    "CallOutcome",
    "CandidateRule",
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
    "InvalidBudgetError",
    "InvalidShareError",
    "InvalidStreakError",
    "JudgeAnswer",
    "JudgeAttemptsExhaustedError",
    "JudgeBackend",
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
    "LabelingError",
    "LabelingLocationSettings",
    "LabelingSettings",
    "VllmJudgeBackend",
]
