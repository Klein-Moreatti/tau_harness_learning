"""Chapter 2: messages, tool descriptions, and the Provider boundary."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


type JSONPrimitive = str | int | float | bool | None
type JSONValue = JSONPrimitive | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: JSONObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class UserMessage:
    content: str
    role: str = field(default="user", init=False)


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    error: str | None = None
    role: str = field(default="assistant", init=False)


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: JSONValue
    is_error: bool = False
    role: str = field(default="tool", init=False)


type Message = UserMessage | AssistantMessage | ToolResultMessage


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: JSONObject


class Provider(Protocol):
    """The Agent Loop depends on this interface, not on a vendor SDK."""

    async def complete(
        self,
        *,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantMessage: ...


class FakeProvider:
    """Return scripted responses and record every request."""

    def __init__(self, responses: Sequence[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[tuple[Message, ...], tuple[ToolSpec, ...]]] = []

    async def complete(
        self,
        *,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantMessage:
        self.calls.append((tuple(messages), tuple(tools)))
        if not self._responses:
            raise RuntimeError("FakeProvider has no scripted response left")
        return self._responses.pop(0)


def message_to_dict(message: Message) -> JSONObject:
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, AssistantMessage):
        return {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in message.tool_calls
            ],
            "error": message.error,
        }
    return {
        "role": "tool",
        "tool_call_id": message.tool_call_id,
        "tool_name": message.tool_name,
        "content": message.content,
        "is_error": message.is_error,
    }


def message_from_dict(data: JSONObject) -> Message:
    role = data.get("role")
    if role == "user":
        return UserMessage(content=str(data.get("content", "")))
    if role == "assistant":
        raw_calls = data.get("tool_calls", [])
        if not isinstance(raw_calls, list):
            raise TypeError("assistant.tool_calls must be a list")
        calls = tuple(
            ToolCall(
                id=str(item["id"]),
                name=str(item["name"]),
                arguments=dict(item.get("arguments", {})),
            )
            for item in raw_calls
            if isinstance(item, dict)
        )
        error = data.get("error")
        return AssistantMessage(
            content=str(data.get("content", "")),
            tool_calls=calls,
            error=None if error is None else str(error),
        )
    if role == "tool":
        return ToolResultMessage(
            tool_call_id=str(data.get("tool_call_id", "")),
            tool_name=str(data.get("tool_name", "")),
            content=data.get("content"),
            is_error=bool(data.get("is_error", False)),
        )
    raise ValueError(f"unknown message role: {role!r}")
