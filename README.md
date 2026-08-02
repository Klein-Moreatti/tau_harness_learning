# 最小可运行 Agent Harness 教程

本仓库实现一个受 Tau 分层思想启发、用一个最小可运行的Harness工程的示例。

作者本人知识水平有限，这是在学习过程中通过整理的笔记设计好章节和内容，然后交由AI进行内容审查生成的Jupyter Notebook。
在各个Jupyter中的实现可能有不够优雅的地方。并且对于 Tau 的理解也可能有偏差，欢迎大家在 Issues 中提出问题和建议。

## 学习顺序

1. `01_tau_architecture_and_boundaries.ipynb`：理解 Agent 组成、分层边界与数据流；
2. `02_core_types_and_provider_layer.ipynb`：学习 Message、Transcript、工具关联与 Provider 协议，并生成 `provider_model.py`；
3. `03_agent_loop_tools_and_errors.ipynb`：学习 Run/Turn、事件、工具执行和错误语义，并生成 `agent_loop.py`；
4. `04_agent_harness_and_lifecycle.ipynb`：学习跨运行状态、快照、Listener、重叠保护与取消，并生成 `harness.py`。

完成四章后，`deepseek_harness_demo/` 使用同一套最小模块组合出真实 DeepSeek Provider、计算器 Tool 和终端 TUI。

```text
provider_model.py  ←  agent_loop.py  ←  harness.py
       02                  03              04
```

三个实现文件位于 `minimal_harness/`，只使用 Python 3.12 标准库。

## 构建 Jupyter 环境

在本目录执行：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe jupyterlab nbconvert ipykernel
```

## 启动

```powershell
.\.venv\Scripts\jupyter-lab.exe
```

Notebook 不需要 API Key，也不会导入 `tau-main/src`。02–04 章按顺序执行时，会把各章展示的模块源码写入 `minimal_harness/`。

## 运行真实 DeepSeek Harness

该示例与 Notebook 共用上面的 `.venv`，TUI 本身没有额外依赖：

```powershell
$env:DEEPSEEK_API_KEY = "你的 API Key"
# 可选：默认值为 deepseek-v4-flash
$env:DEEPSEEK_MODEL = "deepseek-v4-flash"
.\.venv\Scripts\python.exe -m deepseek_harness_demo
```

它会输出 Provider 摘要、完整 AgentEvent 顺序、工具输入/结果和 Harness 运行前后状态。详细说明见 `deepseek_harness_demo/README.md`。

## 完整执行验证

```powershell
$notebooks = @(
  "01_tau_architecture_and_boundaries.ipynb",
  "02_core_types_and_provider_layer.ipynb",
  "03_agent_loop_tools_and_errors.ipynb",
  "04_agent_harness_and_lifecycle.ipynb"
)
foreach ($notebook in $notebooks) {
  & .\.venv\Scripts\jupyter-nbconvert.exe `
    --to notebook --execute --inplace $notebook `
    --ExecutePreprocessor.timeout=180
  if ($LASTEXITCODE -ne 0) { throw "Notebook failed: $notebook" }
}
```
