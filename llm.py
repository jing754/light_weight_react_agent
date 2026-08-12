"""
LLM 调用模块 (Language Model Interface)

封装对 DeepSeek API 的调用，提供统一的聊天接口。
默认使用 DeepSeek 的 OpenAI 兼容 API。

Usage:
    from llm import chat
    response = chat([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ])

Environment Variables:
    DEEPSEEK_API_KEY: DeepSeek API 密钥 (必需)
"""

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env 文件中的环境变量
load_dotenv()

# =============================================================================
# API 配置
# =============================================================================

# 从环境变量读取 API Key
API_KEY: str | None = os.getenv("DEEPSEEK_API_KEY")

if not API_KEY:
    raise ValueError(
        "未找到 DEEPSEEK_API_KEY 环境变量。\n"
        "请在项目根目录创建 .env 文件并添加:\n"
        "    DEEPSEEK_API_KEY=你的API密钥\n"
        "或者设置系统环境变量 DEEPSEEK_API_KEY。\n"
        "获取 API Key: https://platform.deepseek.com/"
    )

# 初始化 OpenAI 兼容客户端
# DeepSeek 提供与 OpenAI API 兼容的接口，
# 只需修改 base_url 即可切换
client: OpenAI = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com",
)

# =============================================================================
# 模型配置
# =============================================================================

# 默认使用的模型名称
# 可选: deepseek-chat (通用), deepseek-reasoner (推理增强)
DEFAULT_MODEL: str = "deepseek-chat"

# 最大 Token 数 (可根据需要调整)
MAX_TOKENS: int = 4096

# 模型温度 (0.0 = 确定性输出, 1.0 = 更多创造性)
TEMPERATURE: float = 0.0


# =============================================================================
# 核心接口
# =============================================================================

def chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """
    调用 DeepSeek 聊天 API，发送消息并返回回复文本。

    Args:
        messages: 消息列表，每条消息包含 "role" 和 "content" 字段
                  role 可选值: "system", "user", "assistant"
        model: 模型名称，默认使用 deepseek-chat
        temperature: 采样温度，0.0-1.0 之间。默认 0.0 (确定性)
        max_tokens: 最大生成 token 数，默认 4096

    Returns:
        LLM 返回的文本内容

    Raises:
        Exception: API 调用失败时抛出异常，调用方应捕获处理

    Examples:
        >>> chat([{"role": "user", "content": "1+1=?"}])
        '1+1=2'

        >>> chat([
        ...     {"role": "system", "content": "只用中文回答"},
        ...     {"role": "user", "content": "What's the weather?"}
        ... ])
        '抱歉，我没有实时天气数据。'
    """
    try:
        response: Any = client.chat.completions.create(
            model=model or DEFAULT_MODEL,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature if temperature is not None else TEMPERATURE,
            max_tokens=max_tokens or MAX_TOKENS,
        )

        # 提取并返回文本内容
        return response.choices[0].message.content

    except Exception as e:
        # 将原始异常重新抛出，由调用方处理
        raise RuntimeError(
            f"DeepSeek API 调用失败: {e}\n"
            f"请检查:\n"
            f"  1. API Key 是否有效\n"
            f"  2. 网络连接是否正常\n"
            f"  3. 账户余额是否充足"
        ) from e
