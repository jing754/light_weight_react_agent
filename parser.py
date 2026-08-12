"""
Action 解析模块 (Action Parser)

从 LLM 的原始文本输出中解析出 ReAct 格式的 Action。
支持解析以下格式:

    Thought: <思考过程>
    Action: <工具名称>
    Action Input: <工具参数>

工具参数支持两种格式:
    1. 纯文本: calculator → Action Input: 25*4
    2. JSON:    weather → Action Input: {"city": "北京"}

References:
    - ReAct 格式规范: https://arxiv.org/abs/2210.03629
"""

import json
import re
from typing import Any


# =============================================================================
# 编译正则表达式 (模块级缓存，提升性能)
# =============================================================================

# 匹配 "Action: xxx" — 提取工具名称
_ACTION_PATTERN: re.Pattern[str] = re.compile(
    r"Action:\s*(.*?)\s*$",
    re.MULTILINE,
)

# 匹配 "Action Input: xxx" — 提取工具参数
_ACTION_INPUT_PATTERN: re.Pattern[str] = re.compile(
    r"Action Input:\s*([\s\S]*?)(?:\n\n|\n(?:Observation|Thought|Action|Final)|\Z)",
    re.MULTILINE,
)


# =============================================================================
# 解析函数
# =============================================================================

def parse_action(text: str) -> dict[str, Any] | None:
    """
    从 LLM 输出文本中解析 Action 指令。

    解析策略:
        1. 正则匹配 Action 行 → 提取工具名称
        2. 正则匹配 Action Input → 提取参数
        3. 尝试将参数解析为 JSON (支持关键字参数)
        4. JSON 解析失败时保留原始字符串 (支持纯文本参数)

    Args:
        text: LLM 的原始输出文本

    Returns:
        解析成功返回 {"action": 工具名, "input": 参数}，
        解析失败返回 None (无法找到 Action 字段)

    Examples:
        >>> parse_action("Action: calculator\\nAction Input: 25*4")
        {'action': 'calculator', 'input': '25*4'}

        >>> parse_action('Action: weather\\nAction Input: {"city": "北京"}')
        {'action': 'weather', 'input': {'city': '北京'}}

        >>> parse_action("Some random text")
        None
    """
    # 步骤 1: 匹配 Action 行
    action_match: re.Match[str] | None = _ACTION_PATTERN.search(text)
    if not action_match:
        return None

    action: str = action_match.group(1).strip()

    # 步骤 2: 匹配 Action Input (可选 — 有些工具可能无参数)
    input_match: re.Match[str] | None = _ACTION_INPUT_PATTERN.search(text)

    if not input_match:
        return {"action": action, "input": ""}

    action_input: str = input_match.group(1).strip()

    # 步骤 3: 尝试将参数解析为 JSON
    # JSON 参数将作为 dict 传递 → tool.run(**kwargs)
    # 纯文本参数将作为 str 传递 → tool.run(*args)
    try:
        parsed: Any = json.loads(action_input)
        if isinstance(parsed, dict):
            action_input = parsed  # type: ignore[assignment]
    except json.JSONDecodeError:
        # 不是 JSON，保留原始字符串即可
        pass

    return {"action": action, "input": action_input}
