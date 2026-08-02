"""使用 DeepSeek、最小 AgentHarness 和计算器工具构成的真实示例工程。"""

from .calculator_tool import CALCULATOR_TOOL
from .deepseek_provider import DeepSeekProvider

__all__ = ["CALCULATOR_TOOL", "DeepSeekProvider"]
