"""
Prompt 构建模块 (Prompt Builder)

为 ReAct Agent 生成 System Prompt。
System Prompt 是发给 LLM 的第一条消息，定义了:
    - Agent 的角色和任务
    - 可用的工具列表
    - 严格的输出格式要求
    - 示例 (Few-shot Examples)

好的 Prompt 设计是 ReAct Agent 可靠运行的关键。
"""

from tools import ToolRegistry


# =============================================================================
# Prompt 模板
# =============================================================================

def build_react_prompt(registry: ToolRegistry) -> str:
    """
    根据工具注册器生成 ReAct Agent 的 System Prompt。

    生成的 Prompt 包含:
        1. Agent 角色定义
        2. 可用工具列表 (从 registry 自动生成)
        3. 输出格式规范 — Thought / Action / Action Input 三段式
        4. 参数格式说明 — JSON 对象 vs 纯文本
        5. Few-shot 示例 — 帮助 LLM 理解格式
        6. Observation 处理规则
        7. Final Answer 终止条件

    Args:
        registry: 工具注册器，包含所有已注册的工具及其描述

    Returns:
        完整的 System Prompt 字符串
    """
    # 从注册器自动生成工具描述文本
    tool_descriptions: str = registry.descriptions()

    prompt: str = f"""你是一个 ReAct (Reasoning + Acting) Agent。
你的工作方式是: 思考 → 行动 → 观察 → 继续思考，直到完成任务。

## 可用工具

{tool_descriptions}

## 输出格式

如果需要调用工具，必须严格按以下格式输出:

```
Thought: <说明为什么需要这个工具、当前的分析思路>
Action: <工具名称>
Action Input: <工具参数>
```

**参数格式规则:**
- 单个参数 (如计算表达式): 直接写参数值
- 多个参数 (如查询天气): 使用 JSON 格式

**示例 1 — 计算器 (单参数):**

```
Thought: 用户想计算 25 乘以 4，我需要使用计算器工具。
Action: calculator
Action Input: 25*4
```

**示例 2 — 天气查询 (JSON 参数):**

```
Thought: 用户想知道北京的天气，我需要调用天气工具。
Action: weather
Action Input: {{"city": "北京"}}
```

## 工作流程

1. 收到用户问题后，先思考是否需要工具
2. 如果需要工具 → 按上述格式输出 Action
3. 你会收到 Observation (工具执行结果)
4. 根据 Observation 判断: 继续使用工具，还是给出最终答案
5. 任务完成时 → 输出 Final Answer

## 重要规则

- 任务完成时，必须以 `Final Answer:` 开头给出答案
- 不要编造工具执行结果，必须等待 Observation
- 如果工具不存在，根据错误提示重新选择
- 如果工具执行失败，检查参数格式后重试
- 尽量用中文回答用户"""

    return prompt
