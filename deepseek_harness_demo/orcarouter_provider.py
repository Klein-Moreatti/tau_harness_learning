"""OrcaRouter Chat Completions provider for the tutorial demo.

OrcaRouter is an OpenAI-compatible AI gateway. It exposes a provider/model
namespace (for example ``deepseek/deepseek-v4-flash``) on a single endpoint,
so this provider reuses ``DeepSeekProvider``'s whole adaptation layer and only
switches the base URL and the default model.
"""

from __future__ import annotations

from .deepseek_provider import DeepSeekProvider


DEFAULT_BASE_URL = "https://api.orcarouter.ai/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4-flash"


class OrcaRouterProvider(DeepSeekProvider):
    """Route the minimal Provider protocol through the OrcaRouter gateway.

    Only the endpoint and the default model change: every message/tool/response
    conversion is inherited from ``DeepSeekProvider`` because both speak the
    OpenAI-compatible Chat Completions protocol.
    """

    DEFAULT_BASE_URL = "https://api.orcarouter.ai/v1"
    DEFAULT_MODEL = "deepseek/deepseek-v4-flash"
