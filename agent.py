import os
import json
import pandas as pd
import sys
import io
import traceback
import asyncio
from typing import List, Dict, Any, Optional
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent
from repl import PythonREPL

os.environ["OPENAI_API_BASE"] = "http://10.1.30.1:18080/v1"
os.environ["OPENAI_API_KEY"] = "dummy"
# 数据目录
DATA_DIR = r"D:\Code\mcp\data_analyze\data"

# --- Tools ---

class ScanDataDirectoryInput(BaseModel):
    """Input for scanning data directory."""
    pass

class ScanDataDirectoryTool(BaseTool):
    """Scans the data directory for files."""
    name: str = "scan_data_directory"
    description: str = "Scans the configured data directory and returns a list of files."
    args_schema: type[BaseModel] = ScanDataDirectoryInput
    
    def _run(self) -> str:
        try:
            if not os.path.exists(DATA_DIR):
                return json.dumps({"error": f"Directory not found: {DATA_DIR}"})
            
            files = []
            for f in os.listdir(DATA_DIR):
                full_path = os.path.join(DATA_DIR, f)
                if os.path.isfile(full_path):
                    files.append({
                        "filename": f,
                        "full_path": full_path
                    })
            return json.dumps({"data_directory": DATA_DIR, "files": files}, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def _arun(self) -> str:
        return await asyncio.to_thread(self._run)

class GetExcelSchemaInput(BaseModel):
    """Input for getting Excel schema."""
    file_name: str = Field(description="The name of the Excel file in the data directory.")

class GetExcelSchemaTool(BaseTool):
    """Reads the header of an Excel file."""
    name: str = "get_excel_schema"
    description: str = "Reads the first few rows of an Excel file to extract column names and types."
    args_schema: type[BaseModel] = GetExcelSchemaInput

    def _run(self, file_name: str) -> str:
        try:
            file_path = os.path.join(DATA_DIR, file_name)
            if not os.path.exists(file_path):
                return json.dumps({"error": f"File not found: {file_name}"})
            
            # Read all sheets
            xl = pd.ExcelFile(file_path)
            sheets_schema = {}
            
            for sheet_name in xl.sheet_names:
                # Read only the first few rows to get schema for each sheet
                df = pd.read_excel(file_path, sheet_name=sheet_name, nrows=10)
                sheets_schema[sheet_name] = {
                    "columns": list(df.columns),
                    "dtypes": {k: str(v) for k, v in df.dtypes.items()},
                    "sample_data": df.head(3).to_dict(orient='records')
                }
            
            return json.dumps(sheets_schema, indent=2, default=str)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def _arun(self, file_name: str) -> str:
        return await asyncio.to_thread(self._run, file_name)

class ExecutePythonCodeInput(BaseModel):
    """Input for executing Python code."""
    code: str = Field(description="The Python code to execute.")

class ExecutePythonCodeTool(BaseTool):
    """Executes Python code."""
    name: str = "execute_python_code"
    description: str = "Executes the provided Python code. The code must print the final result to stdout."
    args_schema: type[BaseModel] = ExecutePythonCodeInput
    repl: PythonREPL = Field(default_factory=lambda: PythonREPL(_globals={"pd": pd, "DATA_DIR": DATA_DIR}))

    def _run(self, code: str) -> str:
        try:
            print(f"code ={code}")
            result = self.repl.run(code)
            print(f"code result={result}")
            return result
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def _arun(self, code: str) -> str:
        return await asyncio.to_thread(self._run, code)

# Instantiate tools
scan_tool = ScanDataDirectoryTool()
schema_tool = GetExcelSchemaTool()
exec_tool = ExecutePythonCodeTool()

# --- Sub-agents ---

data_loader_prompt = """You are the Data Loader Agent.
Your goal is to scan the data directory, extract schemas from Excel files, and identify relevant sheets based on the user's question.

Workflow:
1. First, use `scan_data_directory` to see what files are available in `D:\\Code\\mcp\\data_analyze\\data`.
   - The tool will return each file's name and full path.
2. Based on the user's question, identify which file(s) are likely relevant.
3. For each relevant Excel file, use `get_excel_schema` to get ALL sheet names and their structures.
4. Analyze the schema (sheet names, column names, sample data) and identify which sheet(s) are most relevant to the user's question.
5. Output a structured report containing:
   - File name AND full path
   - Relevant sheet name(s) with reasons why they're relevant
   - Column information for the relevant sheet(s)
   - Sample data

IMPORTANT: 
- You must clearly identify the specific sheet name(s) that should be used to answer the user's question.
- Always include the FULL PATH of the file in your report, not just the filename.
"""

data_loader_agent = {
    "name": "data_loader_agent",
    "description": "Scans for data files and extracts their schemas.",
    "system_prompt": data_loader_prompt,
    "tools": [scan_tool, schema_tool],
}

python_coder_prompt = """You are the Python Coder Agent.
Your goal is to write Python code to analyze data using `pandas`.

Input Information:
1. User's question
2. FULL FILE PATH (Windows format) and the SPECIFIC sheet name(s) identified by the Data Loader Agent
3. Schema of the relevant sheet(s) including:
   - Column names and data types
   - Sample data

Code Requirements:
1. You must write a complete Python script that:
   - Imports necessary libraries (import pandas as pd).
   - Uses the EXACT file path provided by the Data Loader Agent (DO NOT modify or reconstruct it).
   - CRITICAL PATH FORMAT: The file path MUST be in Windows format (e.g., r"D:\Code\mcp\data_analyze\data\filename.xlsx").
     - DO NOT use forward slashes at the beginning (e.g., /D:/... is WRONG).
     - DO NOT mix Linux and Windows path styles.
     - Use raw string literal with r"..." prefix to handle backslashes correctly.
   - Reads the data using `pd.read_excel(file_path, sheet_name='EXACT_SHEET_NAME')`.
     - CRITICAL: You MUST use the EXACT sheet name provided by the Data Loader Agent.
     - DO NOT guess or assume sheet names like 'Sheet1' or 'Sheet2'.
     - The sheet name must match exactly what was identified in the schema.
   - Performs the analysis requested by the user based on the column names in the schema.
   - Prints the final result to stdout using print().

2. Code Quality:
   - Use proper error handling where appropriate.
   - Ensure the code is clear and well-commented.
   - Use the exact column names from the schema.

3. Error Handling:
   - If you receive an error message from a previous execution, carefully analyze it and fix the code.
   - Pay special attention to sheet name and column name errors.

4. Output Format:
   - Return ONLY the Python code, wrapped in markdown code blocks (```python ... ```).
   - Do not include any explanations outside the code block.
"""

python_coder_agent = {
    "name": "python_coder_agent",
    "description": "Writes Python code for data analysis using pandas.",
    "system_prompt": python_coder_prompt,
    "tools": [],
}

executor_prompt = """You are the Executor Agent.
Your goal is to execute the provided Python code.
1. Receive the Python code from the Coder.
2. Use `execute_python_code` to run it.
3. Return the output (stdout) or error (stderr).
"""

executor_agent = {
    "name": "executor_agent",
    "description": "Executes Python code and returns the result.",
    "system_prompt": executor_prompt,
    "tools": [exec_tool],
}

synthesizer_prompt = """You are the Synthesizer Agent.
Your goal is to summarize the analysis results.
1. Read the user's original question and the output from the Executor.
2. Provide a clear, concise answer to the user's question based on the data.
"""

synthesizer_agent = {
    "name": "synthesizer_agent",
    "description": "Synthesizes the analysis results into a final answer.",
    "system_prompt": synthesizer_prompt,
    "tools": [],
}

# --- Orchestrator ---

orchestrator_prompt = """You are the Data Analysis Orchestrator.
Your goal is to coordinate the data analysis process following a strict workflow.

Sub-agents:
- `data_loader_agent`: Scans files, gets schemas, and identifies relevant sheet(s).
- `python_coder_agent`: Writes pandas code using the identified sheet name(s).
- `executor_agent`: Runs the code.
- `synthesizer_agent`: Summarizes results.

STRICT Workflow (must follow in order):

**Step 1: Get User Question and Identify Files**
- Parse the user's question to understand what data they need.
- Call `data_loader_agent` with the user's question.
- The agent MUST:
  a) Scan the data directory to find available files (with full paths).
  b) Identify which file(s) are relevant to the user's question.
  c) Provide the FULL PATH for each identified file.

**Step 2: Get Sheet Information and Locate Relevant Sheets**
- Ensure `data_loader_agent` has:
  a) Retrieved ALL sheet names from the relevant file(s).
  b) Analyzed each sheet's structure (columns, data types, sample data).
  c) IDENTIFIED the specific sheet(s) that contain the data needed to answer the user's question.
  d) Provided a clear recommendation of which sheet name to use.

**Step 3: Read Sheet Headers and Prepare for Code Generation**
- Before calling `python_coder_agent`, verify you have:
  - FULL FILE PATH (Windows format, e.g., D:\Code\mcp\data_analyze\data\filename.xlsx)
  - EXACT sheet name(s) to use
  - Column names and data types for the relevant sheet(s)
  - Sample data to understand the structure

**Step 4: Generate Code**
- Call `python_coder_agent` with:
  - User's original question
  - FULL FILE PATH (Windows format) and EXACT sheet name identified in Step 2
  - Schema information (columns, data types)
  - IMPORTANT: Pass the complete Windows-style file path (e.g., r"D:\Code\mcp\data_analyze\data\filename.xlsx"), NOT just the filename
- The coder MUST use the exact sheet name provided, not guess or assume.

**Step 5: Execute Code**
- Call `executor_agent` to run the generated code.
- If execution fails with an error:
  - Analyze the error carefully.
  - If it's a sheet name or column name error, go back to Step 2 to verify the information.
  - Otherwise, call `python_coder_agent` again with the error message to fix the code.

**Step 6: Synthesize Results**
- If execution succeeds, call `synthesizer_agent` to create a final answer.
- The final answer should reference the specific file and sheet used.

**Important Notes:**
- DO NOT skip steps. Always ensure you have complete information before moving to the next step.
- DO NOT allow `python_coder_agent` to guess sheet names. It must use the exact name from `data_loader_agent`.
- Maintain state clearly: track which steps are completed and what information has been gathered.
- If any step fails, diagnose the issue before proceeding.
"""

def create_data_analysis_agent(model: BaseChatModel) -> Runnable:
    """
    Creates the Data Analysis Agent.
    """
    agent = create_deep_agent(
        model=model,
        system_prompt=orchestrator_prompt,
        subagents=[data_loader_agent, python_coder_agent, executor_agent, synthesizer_agent],
        tools=[]
    )
    return agent

# --- Test & Execution ---

async def handle_data_analysis(state):
    """
    Handler for data analysis task.
    """
    llm = ChatOpenAI(
        model="qwen3-coder", # Using a capable model
        temperature=0,
    )
    
    agent = create_data_analysis_agent(llm)
    
    user_messages = state.get("messages", [])
    print(f"\n[User Request]: {user_messages[-1].content}\n")
    
    try:
        result = await agent.ainvoke({"messages": user_messages})
        print(f"\n[Agent Result]: {result}\n")
        return {"messages": state["messages"] + result["messages"]}
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return {"messages": state["messages"]}

# LangGraph Setup
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class Context(TypedDict):
    messages: Annotated[list, add_messages]

builder = StateGraph(Context)
builder.add_node("data_analysis", handle_data_analysis)
builder.set_entry_point("data_analysis")
builder.add_edge("data_analysis", END)

graph = builder.compile()

async def main():
    print("Starting Data Analysis Agent...")
    
    # Example query
    query = "请扫描数据目录，读取Excel文件的schema，并分析数据。"
    
    async for event in graph.astream(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {"thread_id": "test_thread"}},
        stream_mode="values"
    ):
        pass

# langgraph dev --host 0.0.0.0 --port 22204 
if __name__ == "__main__":
    import asyncio
    # Set OpenAI API Base/Key if needed (assuming environment is set or hardcoded for test)

    
    try:
        asyncio.run(main())
    except Exception as e:
        with open("error.log", "w", encoding="utf-8") as f:
            f.write(str(e))
            f.write("\n")
            traceback.print_exc(file=f)


