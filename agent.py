"""
ReAct Agent 核心模块 (Core Agent Loop)

实现 ReAct (Reasoning + Acting) 模式的 AI Agent。
ReAct 是一种让大语言模型通过"思考 → 行动 → 观察"循环
来逐步解决复杂问题的模式。

工作流程:
    1. 用户输入问题
    2. Agent 判断是否需要调用工具
    3. 如果需要 → 输出 Action (工具名 + 参数)
    4. 执行工具 → 返回 Observation
    5. 根据 Observation 继续思考
    6. 任务完成 → 输出 Final Answer

References:
    - ReAct 论文: https://arxiv.org/abs/2210.03629
    - LangChain ReAct: https://python.langchain.com/docs/modules/agents/
"""

from typing import Any

from llm import chat
from parser import parse_action
from prompt import build_react_prompt
from tools import registry

# =============================================================================
# 常量配置
# =============================================================================

# ReAct 循环最大迭代次数，防止无限循环或 Token 耗尽
MAX_ITERATIONS: int = 10

# 模型响应的结束标记
FINAL_ANSWER_MARKER: str = "Final Answer:"


# =============================================================================
# 核心 Agent 循环
# =============================================================================

def run_agent(user_input: str) -> str:
    """
    运行 ReAct Agent，处理用户输入并返回最终答案。

    核心循环:
        1. 构建包含 system prompt 的消息列表
        2. 调用 LLM 获取响应
        3. 检查是否是最终答案 → 直接返回
        4. 否则解析 Action → 执行工具 → 获取 Observation
        5. 将结果追加到消息历史 → 继续循环
        6. 达到最大迭代次数时强制终止

    Args:
        user_input: 用户的自然语言问题

    Returns:
        Agent 的最终答案字符串
    """
    # =====================================================================
    # 步骤 1: 构建 System Prompt
    # 将所有可用工具的描述注入 prompt，让 LLM 知道可以调用哪些工具
    # =====================================================================
    system_prompt: str = build_react_prompt(registry)

    # =====================================================================
    # 步骤 2: 初始化消息列表
    # 消息历史包含 system prompt 和用户输入，后续会不断追加
    # =====================================================================
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]

    # 迭代计数器，防止无限循环
    iteration: int = 0

    # =====================================================================
    # 步骤 3: ReAct 主循环
    # =====================================================================
    while iteration < MAX_ITERATIONS:
        iteration += 1

        print(f"\n{'='*50}")
        print(f"🔄 第 {iteration} 轮思考...")
        print(f"{'='*50}")

        # -----------------------------------------------------------------
        # 3a. 调用大语言模型
        # 将整个消息历史发给 LLM，它根据上下文决定下一步行动
        # -----------------------------------------------------------------
        try:
            response: str = chat(messages)
        except Exception as e:
            return f"❌ LLM 调用失败: {e}"

        print(f"\n📤 模型输出:\n{response}")

        # -----------------------------------------------------------------
        # 3b. 检查是否为最终答案
        # LLM 输出 "Final Answer:" 表示任务已完成
        # -----------------------------------------------------------------
        if FINAL_ANSWER_MARKER in response:
            final_answer: str = response.split(FINAL_ANSWER_MARKER, 1)[1].strip()
            print(f"\n✅ 任务完成 (共 {iteration} 轮)")
            return final_answer

        # -----------------------------------------------------------------
        # 3c. 解析 Action — 从 LLM 输出中提取工具名和参数
        # -----------------------------------------------------------------
        action: dict[str, Any] | None = parse_action(response)

        if action is None:
            print("\n⚠️ 无法解析模型输出，返回原始响应")
            return response

        action_name: str = action["action"]
        action_input: Any = action["input"]

        # -----------------------------------------------------------------
        # 3d. 查找并执行工具
        # -----------------------------------------------------------------
        tool = registry.get(action_name)

        if tool is None:
            # 工具不存在时，构造错误提示作为 Observation
            observation = (
                f"错误：不存在工具「{action_name}」。\n"
                f"可用工具:\n{registry.descriptions()}\n"
                f"请重新选择工具。"
            )
        else:
            print(f"\n🔧 执行工具: {action_name}")
            print(f"📥 参数: {action_input}")

            # 根据参数类型选择合适的调用方式
            try:
                if isinstance(action_input, dict):
                    # JSON 参数 → 关键字参数传递
                    # 例如: {"city": "北京"} → tool.run(city="北京")
                    observation = tool.run(**action_input)
                else:
                    # 普通字符串参数 → 位置参数传递
                    # 例如: "25*4" → tool.run("25*4")
                    observation = tool.run(action_input)
            except Exception as e:
                observation = (
                    f"工具执行失败: {e}\n"
                    f"请重新检查参数格式。"
                )

        print(f"\n📊 Observation:\n{observation}")

        # -----------------------------------------------------------------
        # 3e. 将本轮交互追加到消息历史
        # 这使 LLM 能在下一轮"看到"之前的工具调用结果
        # -----------------------------------------------------------------
        messages.append({"role": "assistant", "content": response})
        messages.append({
            "role": "user",
            "content": f"Observation:\n{observation}"
        })

    # 达到最大迭代次数
    return (
        f"⚠️ 达到最大迭代次数 ({MAX_ITERATIONS})，任务未完成。\n"
        f"请尝试简化问题或增加 MAX_ITERATIONS。"
    )


# =============================================================================
# 主程序入口
# =============================================================================

if __name__ == "__main__":
    """
    交互式命令行界面 (CLI)。

    使用方式:
        python agent.py
        用户: 北京天气怎么样？
        [Agent 思考并调用工具...]
        最终答案: 北京现在 25℃，多云。

    输入 "exit" 或 "quit" 退出程序。
    """
    print("=" * 50)
    print("🤖 ReAct Agent — 交互式命令行")
    print("=" * 50)
    print("输入 exit 或 quit 退出\n")

    while True:
        try:
            user_input: str = input("\n👤 用户: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("👋 再见!")
            break

        answer: str = run_agent(user_input)
        print(f"\n{'='*50}")
        print(f"🎯 最终答案:\n{answer}")
        print(f"{'='*50}")
