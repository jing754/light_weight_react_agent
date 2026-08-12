# ReAct Agent

一个基于 **ReAct (Reasoning + Acting)** 模式的轻量级 AI Agent 实现，使用 DeepSeek 作为 LLM 后端。

## ✨ 特性

-  **ReAct 模式**: 思考 → 行动 → 观察 循环，让 AI 自主使用工具解决问题
-  **可扩展工具系统**: 简单注册即可添加新工具
- **安全计算器**: 基于 AST 白名单的安全数学表达式求值，杜绝 `eval()` 安全风险
-  **内置工具**: 计算器、天气查询（可替换为真实 API）
- **交互式 CLI**: 开箱即用的命令行对话界面
-  **轻量无框架**: 不依赖 LangChain 等重型框架，核心代码约 300 行

## 📁 项目结构

```
react-agent/
├── agent.py          # 核心 Agent 循环（ReAct 主逻辑）
├── llm.py            # LLM 调用封装（DeepSeek API）
├── parser.py         # Action 解析器（从 LLM 输出提取指令）
├── prompt.py         # Prompt 构建器（生成 System Prompt）
├── tool.py           # 工具系统（Tool + ToolRegistry）
├── tools.py          # 工具实现（计算器、天气查询）
├── requirements.txt  # Python 依赖
├── .env.example      # 环境变量模板
└── .gitignore        # Git 忽略规则
```

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/react-agent.git
cd react-agent
```

### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API Key

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-your-api-key-here
```

> 获取 API Key: [DeepSeek Platform](https://platform.deepseek.com/)

### 4. 运行

```bash
python agent.py
```

示例对话:

```
用户: 北京今天天气怎么样？
🔄 第 1 轮思考...
📤 模型输出:
Thought: 用户询问北京天气，需要调用天气工具
Action: weather
Action Input: {"city": "北京"}

🔧 执行工具: weather
📊 Observation: 25℃，多云

🔄 第 2 轮思考...
🎯 最终答案: 北京今天 25℃，多云。
```

```
用户: 帮我算一下 (35 + 27) * 8
🔄 第 1 轮思考...
🔧 执行工具: calculator
📊 Observation: 496

🎯 最终答案: (35 + 27) × 8 = 496
```

### 5. 退出

输入 `exit` 或 `quit` 退出程序。

## 🔧 添加自定义工具

编辑 `tools.py`，添加你的工具函数并注册：

```python
from tool import Tool, ToolRegistry
from tools import registry

# 1. 定义工具函数
def translate(text: str, target_lang: str = "英文") -> str:
    """简单的翻译模拟（可替换为真实翻译 API）"""
    # 你的逻辑
    return f"「{text}」翻译为{target_lang}: ..."

# 2. 注册工具
registry.register(Tool(
    name="translate",
    func=translate,
    description="翻译文本到目标语言",
    parameters={
        "text": "要翻译的文本",
        "target_lang": "目标语言，如 英文、日文、法文"
    }
))
```

无需修改其他代码，Agent 会自动识别新工具。

## 🧪 切换到其他 LLM 提供商

编辑 `llm.py`，修改 `base_url` 和 `model` 即可切换到任何 OpenAI 兼容 API：

```python
# 示例: 切换到 OpenAI
client = OpenAI(api_key="sk-...", base_url="https://api.openai.com/v1")

# 示例: 切换到本地 Ollama
client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
```

## 📖 原理

ReAct Agent 的工作流程:

```
用户输入 → [Thought → Action → Observation] × N → Final Answer
```

1. **Thought**: Agent 分析当前状态，决定下一步
2. **Action**: 选择并调用合适的工具
3. **Observation**: 获取工具执行结果
4. 循环直到任务完成，输出 **Final Answer**

参考论文: [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)

## 📄 License

MIT License — 详见 [LICENSE](LICENSE) 文件

## ⚠️ 注意事项

- `.env` 文件包含 API Key，请勿提交到 Git（已配置 .gitignore）
- 天气数据为静态模拟数据，实际使用请替换为真实 API
- `eval()` 已替换为 AST 安全求值，但仍建议对生产环境中的用户输入做额外过滤
