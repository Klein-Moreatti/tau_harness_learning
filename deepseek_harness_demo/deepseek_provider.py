"""把 DeepSeek Chat Completions API 适配成教程中的 Provider 协议。

这个模块是模型厂商对象与中立 Message 模型之间唯一的转换边界。Harness 和
Agent Loop 都不需要知道 HTTP、Bearer Token 或 DeepSeek 的响应字段。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from minimal_harness.provider_model import (
    AssistantMessage,
    JSONObject,
    Message,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_SYSTEM_PROMPT = (
    "你是一个简洁的中文助手。凡是需要算术运算时，必须调用 calculate 工具，"
    "不要自行心算；拿到工具结果后再回答用户。"
)
LOGGER = logging.getLogger(__name__)


class DeepSeekAPIError(RuntimeError):
    """DeepSeek 网络请求或响应结构不符合预期。"""


# 注入 transport 可以在测试中走完整 Provider 逻辑，同时禁止真实网络访问。
type JSONTransport = Callable[[str, dict[str, str], JSONObject, float], JSONObject]


class DeepSeekProvider:
    """使用非流式 Chat Completions 实现最小 Provider 协议。"""

    # Class-level defaults: a subclass (e.g. OrcaRouterProvider) can reuse this
    # whole adaptation layer for another OpenAI-compatible endpoint by only
    # overriding these two constants.
    DEFAULT_BASE_URL = DEFAULT_BASE_URL
    DEFAULT_MODEL = DEFAULT_MODEL

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        base_url: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        timeout: float = 60.0,
        max_tokens: int = 1024,
        transport: JSONTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key 不能为空")
        if timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        if max_tokens < 1:
            raise ValueError("max_tokens 必须大于 0")

        self._api_key = api_key
        self.model = model if model is not None else self.DEFAULT_MODEL
        self.base_url = (
            base_url if base_url is not None else self.DEFAULT_BASE_URL
        ).rstrip("/")
        self.system_prompt = system_prompt
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._transport = transport or _post_json

    async def complete(
        self,
        *,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantMessage:
        """发送完整 Transcript，并把一次 DeepSeek 响应转换为 AssistantMessage。"""

        payload = self._build_payload(messages, tools)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        # 只记录请求规模和模型名，不记录 API Key 或完整对话内容。
        LOGGER.info(
            "Provider 请求：model=%s，transcript_messages=%d，tools=%d",
            self.model,
            len(messages),
            len(tools),
        )

        # urllib 是阻塞 API；放入工作线程，避免阻塞 Agent Loop 的事件循环。
        response = await asyncio.to_thread(
            self._transport,
            f"{self.base_url}/chat/completions",
            headers,
            payload,
            self.timeout,
        )
        assistant = _assistant_from_response(response)
        LOGGER.info(
            "Provider 响应：text_chars=%d，tool_calls=%d",
            len(assistant.content),
            len(assistant.tool_calls),
        )
        return assistant

    def _build_payload(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> JSONObject:
        """把中立 Message/ToolSpec 转换成 DeepSeek 的请求 JSON。"""

        api_messages: list[JSONObject] = []
        if self.system_prompt:
            api_messages.append({"role": "system", "content": self.system_prompt})
        api_messages.extend(_message_to_api(message) for message in messages)

        payload: JSONObject = {
            "model": self.model,
            "messages": api_messages,
            "stream": False,
            # 示例关闭 thinking，使工具调用历史只需要标准 Chat Completions 字段。
            "thinking": {"type": "disabled"},
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = [_tool_to_api(tool) for tool in tools]
            payload["tool_choice"] = "auto"
        return payload


def _message_to_api(message: Message) -> JSONObject:
    """序列化一条中立消息，并保留 ToolCall/ToolResult 的引用关系。"""

    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.content}

    if isinstance(message, AssistantMessage):
        content = message.content
        if message.error and not content:
            content = f"Provider error: {message.error}"
        result: JSONObject = {"role": "assistant", "content": content}
        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ]
        return result

    if isinstance(message, ToolResultMessage):
        content = (
            message.content
            if isinstance(message.content, str)
            else json.dumps(message.content, ensure_ascii=False)
        )
        if message.is_error:
            content = f"ERROR: {content}"
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": content,
        }

    raise TypeError(f"不支持的消息类型：{type(message).__name__}")


def _tool_to_api(tool: ToolSpec) -> JSONObject:
    """把中立 ToolSpec 转换为 Chat Completions function tool。"""

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _assistant_from_response(response: JSONObject) -> AssistantMessage:
    """校验响应结构，并解析文本与 function tool calls。"""

    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise DeepSeekAPIError("响应缺少非空 choices")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise DeepSeekAPIError("choices[0] 不是对象")
    raw_message = first_choice.get("message")
    if not isinstance(raw_message, dict):
        raise DeepSeekAPIError("choices[0].message 不是对象")

    content_value = raw_message.get("content")
    content = "" if content_value is None else str(content_value)
    raw_calls = raw_message.get("tool_calls", [])
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise DeepSeekAPIError("message.tool_calls 不是列表")

    calls = tuple(_tool_call_from_api(item) for item in raw_calls)
    if not content and not calls:
        raise DeepSeekAPIError("响应既没有文本，也没有工具调用")
    return AssistantMessage(content=content, tool_calls=calls)


def _tool_call_from_api(raw_call: object) -> ToolCall:
    """解析并校验单个 function tool call。"""

    if not isinstance(raw_call, dict):
        raise DeepSeekAPIError("tool_call 不是对象")
    function = raw_call.get("function")
    if not isinstance(function, dict):
        raise DeepSeekAPIError("tool_call.function 不是对象")

    call_id = raw_call.get("id")
    name = function.get("name")
    raw_arguments = function.get("arguments", "{}")
    if not isinstance(call_id, str) or not call_id:
        raise DeepSeekAPIError("tool_call.id 缺失")
    if not isinstance(name, str) or not name:
        raise DeepSeekAPIError("tool_call.function.name 缺失")

    try:
        arguments = (
            json.loads(raw_arguments)
            if isinstance(raw_arguments, str)
            else raw_arguments
        )
    except json.JSONDecodeError as exc:
        raise DeepSeekAPIError(f"工具参数不是合法 JSON：{exc.msg}") from exc
    if not isinstance(arguments, dict):
        raise DeepSeekAPIError("工具参数必须是 JSON 对象")

    return ToolCall(id=call_id, name=name, arguments=arguments)


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: JSONObject,
    timeout: float,
) -> JSONObject:
    """使用标准库执行一次 HTTPS JSON POST。"""

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(url, data=body, headers=headers, method="POST")

    try:
        with urlopen(request, timeout=timeout) as response:
            raw_body = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise DeepSeekAPIError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise DeepSeekAPIError(f"DeepSeek 网络请求失败：{exc}") from exc

    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise DeepSeekAPIError("DeepSeek 返回了非 JSON 响应") from exc
    if not isinstance(data, dict):
        raise DeepSeekAPIError("DeepSeek 响应顶层不是 JSON 对象")
    return data
