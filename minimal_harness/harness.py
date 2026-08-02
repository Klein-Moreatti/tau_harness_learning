"""围绕单次 Agent Loop 构建的最小有状态 Harness。

Loop 使用调用方传入的依赖和消息列表推进一次运行；AgentHarness 则跨多次
运行持有这份列表，并补充交互式应用需要的生命周期规则：单次运行保护、
事件监听，以及当前运行的取消令牌。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from inspect import isawaitable

from .agent_loop import (
    AgentEvent,
    AgentTool,
    CancellationToken,
    Message,
    Provider,
    UserMessage,
    run_agent_loop,
)


type EventListener = Callable[[AgentEvent], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class AgentHarnessConfig:
    """同一个 Harness 在多次运行之间复用的依赖和限制。"""

    provider: Provider
    tools: tuple[AgentTool, ...] = ()
    max_turns: int = 8


class AgentHarness:
    """持有一份对话历史，并安全地多次调用 ``run_agent_loop``。"""

    def __init__(
        self,
        config: AgentHarnessConfig,
        messages: Sequence[Message] = (),
    ) -> None:
        # 稳定依赖与不断变化的交互状态分开保存。
        self.config = config

        # Harness 持有消息列表；每次 Loop 调用只在本次运行期间借用它。
        self._messages = list(messages)
        self._listeners: list[EventListener] = []

        # 同一份对话历史同一时刻最多只能有一个运行和一个取消令牌。
        self._running = False
        self._token: CancellationToken | None = None

    @property
    def messages(self) -> tuple[Message, ...]:
        """返回结构快照，避免把内部可变列表暴露给调用方。"""

        return tuple(self._messages)

    @property
    def is_running(self) -> bool:
        """当前 Harness 是否正在管理一次尚未结束的 Loop 调用。"""

        return self._running

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        """注册事件观察者，并返回用于取消订阅的回调。"""

        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def prompt(self, content: str) -> AsyncIterator[AgentEvent]:
        """追加一条新的用户消息，然后开始一次运行。"""

        self._ensure_idle()
        self._messages.append(UserMessage(content))
        return self._start()

    def continue_(self) -> AsyncIterator[AgentEvent]:
        """不追加用户消息，直接从已有历史开始一次运行。"""

        self._ensure_idle()
        if not self._messages:
            raise ValueError("cannot continue an empty transcript")
        return self._start()

    def cancel(self) -> bool:
        """请求协作式取消当前运行；没有运行时返回 False。"""

        if self._token is None:
            return False
        self._token.cancel()
        return True

    def _ensure_idle(self) -> None:
        """拒绝第二个并发运行，从而保护对话的因果顺序。"""

        if self._running:
            raise RuntimeError("AgentHarness is already running")

    def _start(self) -> AsyncIterator[AgentEvent]:
        """先创建本次运行的状态，再返回惰性的异步事件迭代器。"""

        self._running = True
        self._token = CancellationToken()
        return self._run(self._token)

    async def _run(self, token: CancellationToken) -> AsyncIterator[AgentEvent]:
        """转发 Loop 事件、通知观察者，并保证最终恢复为空闲状态。"""

        try:
            async for event in run_agent_loop(
                provider=self.config.provider,
                messages=self._messages,
                tools=self.config.tools,
                max_turns=self.config.max_turns,
                token=token,
            ):
                # 使用监听器快照，避免订阅变化干扰当前这一轮通知。
                for listener in tuple(self._listeners):
                    result = listener(event)
                    if isawaitable(result):
                        await result
                yield event
        finally:
            # 正常结束、异常和取消都必须执行同一套清理逻辑。
            if self._token is token:
                self._token = None
            self._running = False
