"""
工具系统模块 (Tool System)

定义工具的抽象封装 (Tool) 和工具注册器 (ToolRegistry)。

架构设计:
    Tool           — 单个工具的封装 (名称 + 函数 + 描述 + 参数说明)
    ToolRegistry   — 工具注册中心，管理所有可用工具

Usage:
    from tool import Tool, ToolRegistry

    registry = ToolRegistry()
    registry.register(Tool(
        name="my_tool",
        func=my_function,
        description="工具描述",
        parameters={"param1": "参数说明"}
    ))
    tool = registry.get("my_tool")
    result = tool.run(arg1, key=value)
"""

from typing import Any, Callable


# =============================================================================
# Tool 类 — 单个工具封装
# =============================================================================

class Tool:
    """
    工具的标准化封装。

    每个 Tool 对应一个可被 Agent 调用的功能函数。
    包含工具的元信息 (名称、描述、参数说明) 和执行入口。

    Attributes:
        name: 工具名称 (唯一标识，Agent 通过此名称调用)
        func: 实际执行的 Python 函数
        description: 工具功能描述 (会展示给 LLM)
        parameters: 参数说明字典，键为参数名，值为说明文本
    """

    def __init__(
        self,
        name: str,
        func: Callable[..., str],
        description: str,
        parameters: dict[str, str] | None = None,
    ) -> None:
        """
        初始化工具实例。

        Args:
            name: 工具的唯一名称 (如 "calculator", "weather")
            func: 工具的执行函数，接收参数并返回字符串结果
            description: 工具功能的自然语言描述 (将出现在 System Prompt 中)
            parameters: 参数说明，形如 {{"param_name": "说明文字"}}
        """
        self.name: str = name
        self.func: Callable[..., str] = func
        self.description: str = description
        self.parameters: dict[str, str] = parameters or {}

    def run(self, *args: Any, **kwargs: Any) -> str:
        """
        执行工具函数。

        支持两种参数传递方式:

        方式 1 — 位置参数 (适用于单个简单参数):
            tool.run("25*4")
            → 内部调用: func("25*4")

        方式 2 — 关键字参数 (适用于 JSON 参数 / 多参数):
            tool.run(city="北京")
            → 内部调用: func(city="北京")

        Args:
            *args: 位置参数，直接透传给工具函数
            **kwargs: 关键字参数，直接透传给工具函数

        Returns:
            工具函数的返回值 (字符串)
        """
        if args:
            return self.func(*args)
        if kwargs:
            return self.func(**kwargs)
        return "错误: 未提供任何参数"


# =============================================================================
# ToolRegistry 类 — 工具注册中心
# =============================================================================

class ToolRegistry:
    """
    工具注册中心 — 管理所有可用工具的注册、查询和描述生成。

    采用字典存储工具，以工具名为 Key，实现 O(1) 的查找效率。

    Usage:
        registry = ToolRegistry()
        registry.register(tool)
        tool = registry.get("tool_name")
        desc = registry.descriptions()  # 生成给 LLM 的工具说明
    """

    def __init__(self) -> None:
        """初始化空的工具注册表。"""
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """
        注册一个工具到注册中心。

        如果同名工具已存在，将被覆盖 (后注册的优先)。

        Args:
            tool: 要注册的 Tool 实例

        Example:
            registry.register(Tool(
                name="calculator",
                func=my_calc,
                description="计算器",
                parameters={"expression": "数学表达式"}
            ))
        """
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """
        根据工具名称获取工具实例。

        Args:
            name: 工具名称

        Returns:
            对应的 Tool 实例，未找到时返回 None

        Example:
            tool = registry.get("calculator")
            if tool:
                result = tool.run("2+3")
        """
        return self._tools.get(name)

    def descriptions(self) -> str:
        """
        自动生成所有工具的说明文本。

        遍历所有已注册工具，生成格式化的工具说明，
        这段文本会直接嵌入 System Prompt 中供 LLM 理解。

        Returns:
            格式化的工具描述字符串

        Example:
            >>> print(registry.descriptions())
            工具名称: calculator
            功能: 计算数学表达式
            参数:
              - expression: 需要计算的数学表达式
        """
        if not self._tools:
            return "（暂无可用工具）"

        lines: list[str] = []
        for tool in self._tools.values():
            # 格式化参数说明
            params_text: str = ""
            if tool.parameters:
                params_text = "\n".join(
                    f"  - {name}: {desc}"
                    for name, desc in tool.parameters.items()
                )
            else:
                params_text = "  (无参数)"

            lines.append(f"""工具名称: {tool.name}
功能: {tool.description}
参数:
{params_text}""")

        return "\n\n".join(lines)

    def list_tools(self) -> list[str]:
        """
        列出所有已注册的工具名称。

        Returns:
            工具名称列表
        """
        return list(self._tools.keys())

    def __len__(self) -> int:
        """返回已注册工具的数量。"""
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        """支持 'name' in registry 语法。"""
        return name in self._tools
