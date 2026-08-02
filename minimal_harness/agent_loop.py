"""Chapter 3: a minimal model-tool-model Agent Loop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass

from .provider_model import (
    AssistantMessage,
    FakeProvider,
    JSONValue,
    JSONObject,
    Message,
    Provider,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)


class CancellationToken:
    def __init__(self) -> None:
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise asyncio.CancelledError


type ToolExecutor = Callable[[JSONObject, CancellationToken], Awaitable[JSONValue]]


@dataclass(frozen=True, slots=True)
class AgentTool:
    spec: ToolSpec
    execute: ToolExecutor

    @property
    def name(self) -> str:
        return self.spec.name


@dataclass(frozen=True, slots=True)
class AgentEvent:
    kind: str
    turn: int | None = None
    message: Message | None = None
    tool_call: ToolCall | None = None
    detail: str = ""


async def run_agent_loop(
    *,
    provider: Provider,
    messages: list[Message],
    tools: Sequence[AgentTool] = (),
    max_turns: int = 8,
    token: CancellationToken | None = None,
) -> AsyncIterator[AgentEvent]:
    """Mutate ``messages`` and emit events until a final answer or error."""

    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    token = token or CancellationToken()
    tools_by_name = {tool.name: tool for tool in tools}
    tool_specs = tuple(tool.spec for tool in tools)
    yield AgentEvent("run_start")

    for turn in range(1, max_turns + 1):
        token.raise_if_cancelled()
        yield AgentEvent("turn_start", turn=turn)

        try:
            assistant = await provider.complete(
                messages=tuple(messages),
                tools=tool_specs,
            )
            token.raise_if_cancelled()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            assistant = AssistantMessage(error=f"ProviderError: {exc}")

        messages.append(assistant)
        yield AgentEvent("message", turn=turn, message=assistant)

        if assistant.error:
            yield AgentEvent("turn_end", turn=turn, detail="provider_error")
            yield AgentEvent("run_end", turn=turn, detail="provider_error")
            return

        if not assistant.tool_calls:
            yield AgentEvent("turn_end", turn=turn, detail="final_answer")
            yield AgentEvent("run_end", turn=turn, detail="final_answer")
            return

        for call in assistant.tool_calls:
            token.raise_if_cancelled()
            yield AgentEvent("tool_start", turn=turn, tool_call=call)
            tool = tools_by_name.get(call.name)

            if tool is None:
                result = ToolResultMessage(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    content=f"unknown tool: {call.name}",
                    is_error=True,
                )
            else:
                try:
                    content = await tool.execute(call.arguments, token)
                    token.raise_if_cancelled()
                    result = ToolResultMessage(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        content=content,
                    )
                except asyncio.CancelledError:
                    result = ToolResultMessage(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        content="tool execution cancelled",
                        is_error=True,
                    )
                    messages.append(result)
                    yield AgentEvent(
                        "tool_end",
                        turn=turn,
                        message=result,
                        tool_call=call,
                        detail="cancelled",
                    )
                    raise
                except Exception as exc:
                    result = ToolResultMessage(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        content=f"{type(exc).__name__}: {exc}",
                        is_error=True,
                    )

            messages.append(result)
            yield AgentEvent(
                "tool_end",
                turn=turn,
                message=result,
                tool_call=call,
            )

        yield AgentEvent("turn_end", turn=turn, detail="tool_calls_completed")

    error = AssistantMessage(error=f"stopped after max_turns={max_turns}")
    messages.append(error)
    yield AgentEvent("message", turn=max_turns, message=error)
    yield AgentEvent("run_end", turn=max_turns, detail="max_turns")
