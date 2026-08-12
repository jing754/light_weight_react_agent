"""
工具定义模块 (Tool Definitions)

本模块定义了 ReAct Agent 可用的所有工具。
每个工具通过 Tool 类封装，并注册到 ToolRegistry 中进行统一管理。

Available Tools:
    - calculator: 安全地计算数学表达式
    - weather: 查询中国主要城市的天气情况
"""

import ast
import operator
from typing import Any, Dict, Optional, Union

from tool import Tool, ToolRegistry


# =============================================================================
# 安全的数学表达式计算器 (Safe Calculator)
# =============================================================================

# 只允许白名单中的 AST 节点类型和运算符，防止任意代码执行
# ast.Num 在 Python 3.8+ 中已弃用，Python 3.14+ 中已移除
_SAFE_NODES: tuple = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
) + (
    (ast.Num,) if hasattr(ast, "Num") else ()  # Python < 3.14 兼容
)

_SAFE_OPERATORS: Dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> Union[int, float]:
    """
    递归评估 AST 节点，只允许安全的数学运算。

    遍历 AST 树，只处理白名单中的节点类型和运算符。
    如果遇到任何不在白名单中的节点，立即抛出异常。

    Args:
        node: AST 节点

    Returns:
        计算结果 (int 或 float)

    Raises:
        ValueError: 遇到不安全的节点或运算符
    """
    # 检查节点类型是否在白名单中
    if not isinstance(node, _SAFE_NODES):
        raise ValueError(f"不安全的表达式，包含禁止的操作: {type(node).__name__}")

    # 常量: 直接返回值
    # ast.Num 在 Python 3.14+ 已移除，统一使用 ast.Constant
    if isinstance(node, ast.Constant) or (hasattr(ast, "Num") and isinstance(node, ast.Num)):
        value = getattr(node, 'value', getattr(node, 'n', 0))
        if isinstance(value, (int, float)):
            return value
        raise ValueError(f"不支持的值类型: {type(value).__name__}")

    # 二元运算: 递归计算左右子树
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPERATORS:
            raise ValueError(f"不支持的运算符: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _SAFE_OPERATORS[op_type](left, right)

    # 一元运算: 递归计算操作数
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPERATORS:
            raise ValueError(f"不支持的一元运算符: {op_type.__name__}")
        operand = _safe_eval(node.operand)
        return _SAFE_OPERATORS[op_type](operand)

    raise ValueError("无法解析表达式")


def calculator(expression: str) -> str:
    """
    安全地计算数学表达式。

    使用 AST 白名单方式解析和计算表达式，
    只允许基本的数学运算符 (+, -, *, /, //, %, **)，
    杜绝 eval() 带来的任意代码执行风险。

    Args:
        expression: 数学表达式字符串，例如 "25 * 4"、"2 ** 10"、"(3 + 5) * 2"

    Returns:
        计算结果字符串，或错误信息

    Examples:
        >>> calculator("25 * 4")
        '100'
        >>> calculator("2 ** 10")
        '1024'
        >>> calculator("import os")  # 不安全操作被拦截
        '计算出错: 不安全的表达式，包含禁止的操作: ...'
    """
    try:
        # 1. 解析字符串为 AST
        tree = ast.parse(expression.strip(), mode='eval')
        # 2. 安全评估
        result = _safe_eval(tree.body)
        return str(result)
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return f"计算出错: {e}"
    except Exception as e:
        return f"计算出错 (未知错误): {e}"


# =============================================================================
# 天气查询工具 (Weather Query)
# =============================================================================

def weather(city: str) -> str:
    """
    查询中国主要城市的模拟天气数据。

    注意: 这是一个模拟实现，使用静态数据。
    实际应用中应替换为真实的天气 API 调用。

    Args:
        city: 城市名称，例如 "北京"、"上海"、"广州"、"深圳"

    Returns:
        天气信息字符串，包含温度和天气状况
        如果城市不在数据库中，返回提示信息

    Examples:
        >>> weather("北京")
        '25℃，多云'
        >>> weather("东京")
        '暂时没有这个城市的天气数据'
    """
    # 模拟天气数据库 — 可替换为真实 API 调用
    weather_data: Dict[str, str] = {
        "北京": "25℃，多云",
        "上海": "30℃，晴天",
        "广州": "32℃，小雨",
        "深圳": "31℃，多云",
        "成都": "22℃，阴天",
        "杭州": "28℃，晴转多云",
        "武汉": "29℃，晴",
        "南京": "27℃，多云",
    }

    return weather_data.get(
        city,
        f"暂时没有「{city}」的天气数据。可用城市: {', '.join(weather_data.keys())}"
    )


# =============================================================================
# 工具注册 (Tool Registration)
# =============================================================================

# 创建全局工具注册器 (单例)
registry = ToolRegistry()

# 注册计算器工具
registry.register(Tool(
    name="calculator",
    func=calculator,
    description="安全地计算数学表达式，支持加、减、乘、除、幂等基本运算",
    parameters={
        "expression": "需要计算的数学表达式，例如: 25*4, 2**10, (3+5)*2"
    }
))

# 注册天气工具
registry.register(Tool(
    name="weather",
    func=weather,
    description="查询中国主要城市的天气情况（模拟数据）",
    parameters={
        "city": "城市名称，例如: 北京, 上海, 广州, 深圳"
    }
))
