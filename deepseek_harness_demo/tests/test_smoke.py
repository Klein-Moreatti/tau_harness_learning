"""不访问网络的 DeepSeek Harness 完整链路测试。"""

from __future__ import annotations

import json
import unittest

from deepseek_harness_demo.calculator_tool import CALCULATOR_TOOL, evaluate_expression
from deepseek_harness_demo.deepseek_provider import DeepSeekProvider
from minimal_harness.harness import AgentHarness, AgentHarnessConfig
from minimal_harness.provider_model import JSONObject, ToolResultMessage


class ScriptedDeepSeekTransport:
    """模拟两次 DeepSeek HTTP 响应，并记录 Provider 发送的 JSON。"""

    def __init__(self) -> None:
        self.payloads: list[JSONObject] = []

    def __call__(
        self,
        url: str,
        headers: dict[str, str],
        payload: JSONObject,
        timeout: float,
    ) -> JSONObject:
        self.payloads.append(payload)
        assert url == "https://api.deepseek.com/chat/completions"
        assert headers["Authorization"] == "Bearer test-key"
        assert timeout == 3.0

        if len(self.payloads) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": json.dumps(
                                            {"expression": "(17 + 25) * 3"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "计算结果是 126。",
                    }
                }
            ]
        }


class DeepSeekHarnessSmokeTest(unittest.IsolatedAsyncioTestCase):
    async def test_model_tool_model_round_trip(self) -> None:
        transport = ScriptedDeepSeekTransport()
        provider = DeepSeekProvider(
            api_key="test-key",
            timeout=3.0,
            transport=transport,
        )
        harness = AgentHarness(
            AgentHarnessConfig(provider=provider, tools=(CALCULATOR_TOOL,))
        )

        events = [
            event
            async for event in harness.prompt("请计算 (17 + 25) * 3")
        ]

        self.assertEqual(len(transport.payloads), 2)
        self.assertEqual(
            [message.role for message in harness.messages],
            ["user", "assistant", "tool", "assistant"],
        )
        tool_result = harness.messages[2]
        self.assertIsInstance(tool_result, ToolResultMessage)
        assert isinstance(tool_result, ToolResultMessage)
        self.assertEqual(tool_result.content, {"expression": "(17 + 25) * 3", "result": 126})
        self.assertFalse(tool_result.is_error)
        self.assertEqual(transport.payloads[1]["messages"][-1]["role"], "tool")
        self.assertEqual(events[-1].kind, "run_end")
        self.assertFalse(harness.is_running)

    async def test_calculator_rejects_code_execution(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_expression("__import__('os').getcwd()")


if __name__ == "__main__":
    unittest.main()
