# DeepSeek 最小 Harness 工程

这个示例把前四章的三个模块真正组合起来：

```text
终端输入
   ↓
AgentHarness              保存 Transcript 和运行状态
   ↓
run_agent_loop            驱动“模型 → 工具 → 模型”循环
   ├── DeepSeekProvider   调用真实 Chat Completions API
   └── calculate          安全计算基础算术表达式
   ↓
终端事件输出
```

Provider 使用 Python 标准库发送 HTTPS 请求，不需要安装 OpenAI SDK。默认模型是 `deepseek-v4-flash`，可以通过 `DEEPSEEK_MODEL` 修改。

## 通过 OrcaRouter 网关运行

`deepseek_harness_demo` 也可以把请求路由到 [OrcaRouter](https://www.orcarouter.ai)——一个 OpenAI 兼容的 AI 网关。它把多家模型放在 `provider/model` 命名空间后面，例如默认模型就是 `deepseek/deepseek-v4-flash`，同时还提供自适应路由、自动故障转移、可观测性与网关级安全。设置 `PROVIDER=orcarouter` 后，示例会改用 `OrcaRouterProvider`（镜像 `DeepSeekProvider`，只换 base URL 与默认模型）：

```powershell
$env:PROVIDER = "orcarouter"
$env:ORCAROUTER_API_KEY = "你的 API Key"
# 可选；未设置时使用 deepseek/deepseek-v4-flash
$env:ORCAROUTER_MODEL = "deepseek/deepseek-v4-flash"
.\.venv\Scripts\python.exe -m deepseek_harness_demo
```

不设置 `PROVIDER` 时行为保持不变，仍然使用 `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL`。它也在同一端点提供面向 AI 智能体的网关级零信任安全——以默认拒绝的方式审查每个 prompt/response 并管控每一次工具调用，无需改动应用代码。

## 使用与 Notebook 相同的环境

示例与四本 Notebook 共用 `tau_harness_learning/.venv`，不创建第二套环境。如果已经按上级 `README.md` 构建过环境，可以直接跳到“配置与启动”。首次使用时，在 `tau_harness_learning` 目录执行：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe jupyterlab nbconvert ipykernel
```

TUI 没有额外第三方依赖；上面的 Jupyter 包同时服务于四本 Notebook。

## 配置与启动

在 PowerShell 中设置当前终端会话的 API Key：

```powershell
$env:DEEPSEEK_API_KEY = "你的 API Key"
# 可选；未设置时使用 deepseek-v4-flash
$env:DEEPSEEK_MODEL = "deepseek-v4-flash"
.\.venv\Scripts\python.exe -m deepseek_harness_demo
```

程序不会打印或保存 API Key。真实请求会产生 API 用量和费用。

进入界面后可以输入：

```text
请计算 (17 + 25) * 3，并解释计算顺序。
```

预期过程是：DeepSeek 返回 `calculate` ToolCall，Agent Loop 执行工具并追加 ToolResult，随后 DeepSeek 基于结果给出最终答案。使用 `/history` 可以观察完整 Transcript。

界面默认输出以下中间信息：

- Harness 接收 prompt 前后与清理后的 `history` 长度和 `is_running`；
- 每个 `run_start`、`turn_start`、`message`、`tool_start`、`tool_end`、`turn_end` 和 `run_end`；
- Provider 的模型名、输入消息数量、工具数量、返回文本长度和 ToolCall 数量。

日志不会包含 API Key，也不会输出完整 HTTP 请求正文。

## 离线验证

测试使用注入的本地响应走完真实 Provider 转换、Agent Loop、计算器和 Harness，不访问网络，也不需要 API Key：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s deepseek_harness_demo/tests -v
```

## 文件职责

- `deepseek_provider.py`：中立 Message 与 DeepSeek JSON 之间的适配边界；
- `orcarouter_provider.py`：复用 `DeepSeekProvider` 的适配层，只切换为 OrcaRouter 网关端点；
- `calculator_tool.py`：使用 AST 白名单实现的计算器 Tool；
- `app.py`：终端输入与 AgentEvent 渲染，支持 `PROVIDER` 环境变量选择 DeepSeek 或 OrcaRouter；
- `tests/test_smoke.py`：无网络的完整工具调用测试；
- `tests/test_orcarouter_smoke.py`：无网络的 OrcaRouter 完整工具调用测试。

DeepSeek API 参考：[首次调用](https://api-docs.deepseek.com/guides/function_calling/)与[工具调用](https://api-docs.deepseek.com/guides/tool_calls)。
