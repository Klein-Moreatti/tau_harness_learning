"""最小终端 TUI：读取用户输入，渲染 Harness 事件。"""

from __future__ import annotations

import asyncio
import logging
import os

from minimal_harness.agent_loop import AgentEvent
from minimal_harness.harness import AgentHarness, AgentHarnessConfig
from minimal_harness.provider_model import (
    AssistantMessage,
    Message,
    ToolResultMessage,
)

from .calculator_tool import CALCULATOR_TOOL
from .deepseek_provider import DeepSeekProvider
from .orcarouter_provider import OrcaRouterProvider


PROVIDER_ENV = "PROVIDER"
DEFAULT_PROVIDER = "deepseek"


BANNER = """
============================================================
 {provider} Minimal Harness
 输入算术问题，例如：请计算 (17 + 25) * 3
 命令：/help  /history  /new  /exit
============================================================
""".strip()

HELP = """
/help     显示帮助
/history  显示当前 Harness 持有的 Transcript
/new      新建一段空会话
/exit     退出程序

普通文本会传给 harness.prompt()。模型需要算术时会调用 calculate 工具。
""".strip()


def _provider_selection() -> tuple[str, type[DeepSeekProvider], str, str]:
    """Resolve (provider_name, provider_cls, api_key_env, model_env) from the environment."""

    provider = os.environ.get(PROVIDER_ENV, DEFAULT_PROVIDER).strip().lower()
    if provider == "orcarouter":
        return "orcarouter", OrcaRouterProvider, "ORCAROUTER_API_KEY", "ORCAROUTER_MODEL"
    return "deepseek", DeepSeekProvider, "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"


def create_harness(
    *,
    api_key: str,
    model: str,
    provider_cls: type[DeepSeekProvider],
) -> AgentHarness:
    """组合真实 Provider、计算器工具和跨运行 Harness。"""

    provider = provider_cls(api_key=api_key, model=model)
    config = AgentHarnessConfig(
        provider=provider,
        tools=(CALCULATOR_TOOL,),
        max_turns=6,
    )
    return AgentHarness(config)


def render_event(event: AgentEvent) -> None:
    """把每类 Loop 事件转换成可观察的终端日志。"""

    if event.kind == "run_start":
        print("[Loop] Run 开始")
        return

    if event.kind == "turn_start":
        print(f"[Loop] Turn {event.turn} 开始")
        return

    if event.kind == "tool_start" and event.tool_call is not None:
        print(f"\n[工具请求] {event.tool_call.name} {event.tool_call.arguments}")
        return

    if event.kind == "tool_end" and isinstance(event.message, ToolResultMessage):
        status = "失败" if event.message.is_error else "完成"
        print(f"[工具{status}] {event.message.content}")
        return

    if event.kind == "message" and isinstance(event.message, AssistantMessage):
        if event.message.error:
            print(f"\n[模型错误] {event.message.error}")
        elif event.message.tool_calls:
            names = ", ".join(call.name for call in event.message.tool_calls)
            print(f"[模型消息] 请求 {len(event.message.tool_calls)} 个工具：{names}")
            if event.message.content:
                print(f"[模型文本] {event.message.content}")
        elif event.message.content:
            print(f"\n[模型回复] {event.message.content}")
        return

    if event.kind == "turn_end":
        print(f"[Loop] Turn {event.turn} 结束：{event.detail}")
        return

    if event.kind == "run_end":
        print(f"[Loop] Run 结束：{event.detail}")


def render_history(messages: tuple[Message, ...]) -> None:
    """显示 Harness 返回的不可变 Transcript 快照。"""

    if not messages:
        print("\n[历史为空]")
        return

    print("\n---------------- Transcript ----------------")
    for index, message in enumerate(messages, start=1):
        if isinstance(message, AssistantMessage) and message.tool_calls:
            calls = ", ".join(
                f"{call.name}({call.arguments})" for call in message.tool_calls
            )
            summary = message.content or f"请求工具：{calls}"
        elif isinstance(message, ToolResultMessage):
            summary = f"{message.tool_name} -> {message.content}"
        else:
            summary = getattr(message, "content", "")
        print(f"{index:>2}. {message.role:<9} {summary}")
    print("--------------------------------------------")


async def run_tui(
    *,
    api_key: str,
    model: str,
    provider_name: str,
    provider_cls: type[DeepSeekProvider],
) -> None:
    """运行输入循环；每条普通输入对应 Harness 的一次 Run。"""

    harness = create_harness(api_key=api_key, model=model, provider_cls=provider_cls)
    print(BANNER.format(provider=provider_name.title()))
    print(f"model: {model}")

    while True:
        try:
            user_input = (await asyncio.to_thread(input, "\n你> ")).strip()
        except EOFError:
            print("\n再见。")
            return

        if not user_input:
            continue
        if user_input == "/exit":
            print("再见。")
            return
        if user_input == "/help":
            print(HELP)
            continue
        if user_input == "/history":
            render_history(harness.messages)
            continue
        if user_input == "/new":
            harness = create_harness(
                api_key=api_key, model=model, provider_cls=provider_cls
            )
            print("[已创建新会话]")
            continue
        if user_input.startswith("/"):
            print("[未知命令] 输入 /help 查看可用命令。")
            continue

        # 运行前先显示 Harness 状态，方便观察 prompt 如何接管生命周期。
        print(
            f"[Harness] 接收 prompt：history={len(harness.messages)}，"
            f"is_running={harness.is_running}"
        )
        stream = harness.prompt(user_input)
        print(
            f"[Harness] 已创建事件流：history={len(harness.messages)}，"
            f"is_running={harness.is_running}"
        )

        # 完整消费异步事件流，Provider、工具和 finally 才会全部推进。
        async for event in stream:
            render_event(event)
        print(
            f"[Harness] 本次运行清理完成：history={len(harness.messages)}，"
            f"is_running={harness.is_running}"
        )


def main() -> int:
    """读取环境变量并启动 TUI；从不回显 API Key。"""

    provider_name, provider_cls, api_key_env, model_env = _provider_selection()
    api_key = os.environ.get(api_key_env, "").strip()
    model = os.environ.get(model_env, "").strip() or provider_cls.DEFAULT_MODEL
    if not api_key:
        print(f"缺少 {api_key_env}，尚未发起任何网络请求。")
        print(f"请先按 deepseek_harness_demo/README.md 设置环境变量。")
        return 2

    # 默认显示 Provider 摘要日志；日志格式不包含 Secret 或完整请求正文。
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    try:
        asyncio.run(
            run_tui(
                api_key=api_key,
                model=model,
                provider_name=provider_name,
                provider_cls=provider_cls,
            )
        )
    except KeyboardInterrupt:
        print("\n已退出。")
    return 0
