"""一个只允许基础算术的安全计算器工具。"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

from minimal_harness.agent_loop import AgentTool, CancellationToken
from minimal_harness.provider_model import JSONObject, JSONValue, ToolSpec


type BinaryOperator = Callable[[int | float, int | float], int | float]
type UnaryOperator = Callable[[int | float], int | float]

_BINARY_OPERATORS: dict[type[ast.operator], BinaryOperator] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], UnaryOperator] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPRESSION_LENGTH = 200
_MAX_DEPTH = 20
_MAX_ABSOLUTE_RESULT = 1_000_000_000_000


def evaluate_expression(expression: str) -> int | float:
    """只解释数字和白名单算术运算符，不执行任意 Python 代码。"""

    if not expression.strip():
        raise ValueError("expression 不能为空")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("expression 过长")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("expression 不是合法算术表达式") from exc
    return _evaluate_node(tree.body, depth=0)


def _evaluate_node(node: ast.AST, *, depth: int) -> int | float:
    """递归解释经过白名单限制的 AST 节点。"""

    if depth > _MAX_DEPTH:
        raise ValueError("expression 嵌套过深")

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("只允许整数和浮点数")
        return _validate_result(node.value)

    if isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("不支持这个一元运算符")
        value = _evaluate_node(node.operand, depth=depth + 1)
        return _validate_result(operation(value))

    if isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("不支持这个二元运算符")
        left = _evaluate_node(node.left, depth=depth + 1)
        right = _evaluate_node(node.right, depth=depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("指数绝对值不能超过 12")
        return _validate_result(operation(left, right))

    # 函数调用、属性访问、变量名、列表等节点都会在这里被拒绝。
    raise ValueError(f"不允许的表达式节点：{type(node).__name__}")


def _validate_result(value: int | float) -> int | float:
    """限制结果规模，避免无穷值或超大整数消耗资源。"""

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("计算结果不是有限数")
    if abs(value) > _MAX_ABSOLUTE_RESULT:
        raise ValueError("计算结果绝对值过大")
    return value


async def _execute_calculator(
    arguments: JSONObject,
    token: CancellationToken,
) -> JSONValue:
    """从模型参数中读取表达式，并返回结构化工具结果。"""

    token.raise_if_cancelled()
    expression = arguments.get("expression")
    if not isinstance(expression, str):
        raise ValueError("expression 必须是字符串")

    result = evaluate_expression(expression)
    token.raise_if_cancelled()
    return {"expression": expression, "result": result}


CALCULATOR_TOOL = AgentTool(
    spec=ToolSpec(
        name="calculate",
        description="计算一个基础算术表达式。涉及算术时必须使用此工具。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "只包含数字、括号和 + - * / // % ** 的表达式",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    ),
    execute=_execute_calculator,
)
