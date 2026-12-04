import datetime

from banhammer.labeling import HostedModelSettings, JudgeRequest, OpenRouterSettings
from judge_double import request_for

HOSTED_MODEL = "qwen/qwen3.5-397b-a17b"
PROVIDER = "parasail/fp8"
PROVIDER_NAME = "Parasail"
QUANTIZATION = "fp8"
PINNED_ON = datetime.date(2026, 12, 4)
BASE_URL = "https://openrouter.ai/api"
REVISION = "provider=parasail/fp8;quantization=fp8;pinned_on=2026-12-04"


def hosted_model(**overrides: object) -> HostedModelSettings:
    values: dict[str, object] = {
        "model": HOSTED_MODEL,
        "provider": PROVIDER,
        "provider_name": PROVIDER_NAME,
        "quantization": QUANTIZATION,
        "pinned_on": PINNED_ON,
    }
    return HostedModelSettings.model_validate(values | overrides)


def openrouter_settings(**overrides: object) -> OpenRouterSettings:
    values: dict[str, object] = {
        "base_url": BASE_URL,
        "timeout": 5.0,
        "max_attempts": 3,
        "retry_delay": 0.0,
        "retry_max_delay": 4.0,
        "retry_after_max": 30.0,
        "max_cost_usd": 30.0,
        "max_call_cost_usd": 0.05,
        "start_new_ledger": False,
    }
    return OpenRouterSettings.model_validate(values | overrides)


def hosted_request(text: str = "!x", system: str = "system") -> JudgeRequest:
    return request_for(text, system).model_copy(
        update={"model": HOSTED_MODEL, "revision": hosted_model().revision}
    )
