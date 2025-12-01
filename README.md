# 数据分析智能体 (Data Analysis Agent)

一个基于 `deepagents` 和 `LangGraph` 构建的会话式数据分析智能体，旨在自动执行 Excel 文件的数据分析任务。

## 概览

该智能体采用基于会话的架构来管理状态和执行环境。它具备以下能力：
- 定位并检查 Excel 文件。
- 分析数据结构（工作表、列）。
- 生成并执行 Python 代码以进行数据分析。
- 根据分析结果提供总结和见解。

## 特性

- **会话管理**：每次分析都在独立的会话中运行，拥有自己的工作区和执行上下文。
- **Excel 集成**：提供专用工具读取 Excel 表头、工作表名称和内容 (`get_excel_info`, `read_excel_head`)。
- **代码执行**：安全地执行生成的 Python 代码以进行复杂的计算 (`run_python_code`)。
- **安全文件访问**：将文件访问限制在指定的 `data` 目录中，防止未经授权的访问 (`get_file_path`)。
- **LangGraph 集成**：提供与 LangGraph 的开箱即用集成，便于开发和部署。

## 架构

### 核心组件

- **`DataAnalysisSession`**：管理智能体生命周期、工作区设置和工具初始化的主类。
- **`AppSessionConfig`**：用于会话参数（session_id、目录、模型设置）的配置数据类。
- **`FilesystemBackend`**：为智能体提供文件系统后端，以便在其工作目录中读写文件。

### 工具

智能体配备了以下工具：
1.  **`get_excel_info(file_path)`**：返回工作表名称和列标题。
2.  **`read_excel_head(file_path, sheet_name, n_rows)`**：以 Markdown 表格形式返回工作表的前几行。
3.  **`get_file_path(filename)`**：解析并验证 `data` 目录内的文件路径。
4.  **`run_python_code(code)`**：执行 Python 代码并捕获输出/错误。
5.  **`run_shell_command(command)`**：执行 Shell 命令（需谨慎使用）。

## 配置

智能体需要以下环境变量（可以在 `agent.py` 或环境中设置）：

- `OPENAI_API_BASE`: OpenAI 兼容 API 的 URL。
- `OPENAI_API_KEY`: API 密钥。

## 目录结构

- `agent.py`: 智能体主要实现文件。
- `data/`: 用于存储输入 Excel 文件的目录。
- `sessions/`: 创建会话工作区的目录。
- `cache/`: 缓存目录（如果使用）。

## 用法

### 独立运行

你可以直接使用 `agent.py` 中的 `main` 函数运行智能体：

```python
async def main():
    config = AppSessionConfig(
        session_id="test_session",
        workspace_base=os.path.join(BASE_DIR, "sessions")
    )
    session = DataAnalysisSession(config)
    
    # 发送查询
    response = await session.send_message("分析 data.xlsx 中的销售数据")
    print(response)
    
    session.stop()
```

### 使用 LangGraph Dev 运行

`agent.py` 文件暴露了 `make_graph` 函数和 `handle_data_analysis` 节点，使其与 LangGraph 兼容。

1.  确保 `langgraph.json` 配置指向 `agent.py:make_graph`。
2.  运行 LangGraph 开发服务器。

## 工作流程

智能体遵循严格的分析工作流程：
1.  **定位文件**：找到目标 Excel 文件。
2.  **检查结构**：获取工作表名称和表头。
3.  **分析相关性**：确定哪些数据与用户查询相关。
4.  **数据预览**：检查前几行以了解数据格式。
5.  **代码生成与执行**：编写并运行 Python 代码以计算结果。
6.  **评估与总结**：解释结果并回答用户的问题。
