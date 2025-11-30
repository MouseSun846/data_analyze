"""
Data Analysis Agent with Session Architecture

Refactored to use a Session-based architecture inspired by TaskWeaver and deepagents-cli.
Uses create_deep_agent for the agent implementation.
"""

import os
import sys
import shutil
import asyncio
import traceback
import json
import subprocess
import io
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Literal

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END

from deepagents.graph import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend

# Configuration
os.environ["OPENAI_API_BASE"] = "http://10.1.30.1:18080/v1"
os.environ["OPENAI_API_KEY"] = "dummy"

# Default Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "cache")


def get_excel_info(file_path: str) -> str:
    """
    Get information about an Excel file, including sheet names and column headers.
    
    Args:
        file_path: The path to the Excel file.
        
    Returns:
        A string containing the sheet names and their corresponding column headers.
    """
    try:
        # Check if file exists
        if not os.path.exists(file_path):
            return f"Error: File '{file_path}' not found."
            
        xl = pd.ExcelFile(file_path)
        info = []
        for sheet_name in xl.sheet_names:
            df = xl.parse(sheet_name, nrows=0)
            columns = df.columns.tolist()
            info.append(f"Sheet: '{sheet_name}'\nColumns: {', '.join(columns)}")
        return "\n\n".join(info)
    except Exception as e:
        return f"Error reading Excel file: {str(e)}"


def read_excel_head(file_path: str, sheet_name: str, n_rows: int = 5) -> str:
    """
    Read the first few rows of an Excel sheet to understand its structure.
    
    Args:
        file_path: The path to the Excel file.
        sheet_name: The name of the sheet to read.
        n_rows: The number of rows to read (default: 5).
        
    Returns:
        A markdown table representation of the first n_rows.
    """
    try:
        if not os.path.exists(file_path):
            return f"Error: File '{file_path}' not found."
            
        df = pd.read_excel(file_path, sheet_name=sheet_name, nrows=n_rows, header=None)
        return df.to_markdown(index=False)
    except Exception as e:
        return f"Error reading Excel head: {str(e)}"


def get_file_path(filename: str) -> str:
    """
    Get the full path of a file in the data directory.
    
    Args:
        filename: The name of the file.
        
    Returns:
        The full absolute path of the file if it exists in the data directory.
    """
    # Securely resolve the path
    try:
        # Normalize paths
        base_path = os.path.abspath(DATA_DIR)
        full_path = os.path.abspath(os.path.join(base_path, filename))
        
        # Check if the resolved path is within the base path (prevent directory traversal)
        if not full_path.startswith(base_path):
            return f"Error: Access denied. File must be within {DATA_DIR}."
            
        if not os.path.exists(full_path):
            return f"Error: File '{filename}' not found in data directory."
            
        return full_path
    except Exception as e:
        return f"Error resolving file path: {str(e)}"


def run_python_code(code: str) -> str:
    """
    Execute Python code and return the output.
    
    Args:
        code: The Python code to execute.
        
    Returns:
        The stdout and stderr captured from the execution.
    """
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    
    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            exec(code, globals())
        output = stdout_capture.getvalue()
        error = stderr_capture.getvalue()
        if error:
            return f"Output:\n{output}\n\nError:\n{error}"
        return output if output else "Code executed successfully (no output)."
    except Exception as e:
        return f"Error executing code: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"


def run_shell_command(command: str) -> str:
    """
    Execute a shell command and return the output.
    
    Args:
        command: The shell command to execute.
        
    Returns:
        The stdout and stderr captured from the execution.
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60
        )
        output = result.stdout
        error = result.stderr
        if error:
            return f"Output:\n{output}\n\nError:\n{error}"
        return output if output else "Command executed successfully (no output)."
    except Exception as e:
        return f"Error executing command: {str(e)}"


@dataclass
class AppSessionConfig:
    """Configuration for the session."""
    session_id: str
    workspace_base: str
    data_dir: str = DATA_DIR
    cache_dir: str = CACHE_DIR
    max_round: int = 10
    model_name: str = "qwen3-coder"


@dataclass
class SessionMetadata:
    session_id: str
    workspace: str
    execution_cwd: str


class DataAnalysisSession:
    """
    Manages the lifecycle of a data analysis session, including workspace setup,
    configuration, and the execution of the agent graph.
    """

    def __init__(self, config: AppSessionConfig):
        self.config = config
        self.session_id = config.session_id
        
        # Workspace setup
        self.workspace = os.path.join(config.workspace_base, self.session_id)
        self.execution_cwd = os.path.join(self.workspace, "cwd")
        
        self.metadata = SessionMetadata(
            session_id=self.session_id,
            workspace=self.workspace,
            execution_cwd=self.execution_cwd,
        )
        
        self._init_workspace()
        
        # Initialize Deep Agent
        # We use FilesystemBackend to give the agent access to the execution_cwd
        self.backend = FilesystemBackend(root_dir=self.execution_cwd)
        
        # Initialize Model
        self.model = ChatOpenAI(
            model=self.config.model_name,
            temperature=0,
        )
        
        system_prompt = """You are a data analysis agent. You can read files, write code, and analyze data.
        
        Follow this analysis workflow:
        Instruction: Use the `write_todos` tool to plan and track the following steps. Update the todo list status as you progress.
        1. Locate Excel file based on the question. Use `get_file_path` to find the full path.
        2. Get all sheet info and headers for the Excel file using `get_excel_info`.
        3. Analyze which sheets and columns are relevant to the user's question.
        4. Analyze which row the data starts from for each sheet. Use `read_excel_head` to inspect the first few rows if needed.
        5. Generate Python code to calculate based on the analysis. Use `run_python_code` to execute it.
        6. Evaluate if the calculation result is relevant to the user input.
        7. Provide a summary.
        """
        
        # Create the agent
        self.agent = create_deep_agent(
            model=self.model,
            backend=self.backend,
            tools=[get_excel_info, get_file_path, read_excel_head, run_python_code, run_shell_command],
            system_prompt=system_prompt
        )
        
        print(f"[Session] Initialized session {self.session_id} at {self.workspace}")

    def _init_workspace(self):
        """Initialize the session workspace directories."""
        if not os.path.exists(self.workspace):
            os.makedirs(self.workspace)
        if not os.path.exists(self.execution_cwd):
            os.makedirs(self.execution_cwd)
        
        # Ensure data directory exists
        if not os.path.exists(self.config.data_dir):
            os.makedirs(self.config.data_dir)

    async def send_message(self, message: str, files: Optional[List[Dict]] = None) -> str:
        """
        Send a message to the session and get the response.
        """
        print(f"[Session] Processing message: {message}")
        
        # Handle file uploads if any
        if files:
            for file_info in files:
                self._upload_file(file_info["name"], file_info.get("content"))

        # Run the agent
        inputs = {
            "messages": [HumanMessage(content=message)],
        }
        
        config = {"configurable": {"thread_id": self.session_id}}
        
        final_response = ""
        
        # Stream the execution
        async for event in self.agent.astream(inputs, config=config):
            # Handle different stream events if needed
            for key, value in event.items():
                print(f"[Stream] Event from node: {key}:{value}")
                if key == "agent":
                    last_msg = value.get("messages", [])[-1]
                    if isinstance(last_msg, BaseMessage):
                        final_response = last_msg.content
        
        return final_response

    def _upload_file(self, name: str, content: Optional[bytes] = None) -> str:
        """Upload a file to the execution cwd."""
        target_path = os.path.join(self.execution_cwd, name)
        if content:
            with open(target_path, "wb") as f:
                f.write(content)
        return target_path

    def stop(self):
        """Stop the session."""
        print(f"[Session] Session {self.session_id} stopped.")


# --- Integration with LangGraph Dev ---

# Global session instance for the dev server
_session: Optional[DataAnalysisSession] = None

async def handle_data_analysis(state):
    """
    LangGraph node handler that wraps the Session.
    """
    global _session
    if _session is None:
        config = AppSessionConfig(
            session_id="dev_session",
            workspace_base=os.path.join(BASE_DIR, "sessions")
        )
        # Run blocking initialization in a separate thread
        _session = await asyncio.to_thread(DataAnalysisSession, config)
    
    messages = state.get("messages", [])
    if not messages:
        return {"messages": []}
    
    last_message = messages[-1]
    if not isinstance(last_message, HumanMessage):
        return {"messages": []}
        
    response_text = await _session.send_message(last_message.content)
    
    return {
        "messages": [HumanMessage(content=response_text)]
    }

# Build a wrapper graph for the dev server entry point
from langgraph.graph import StateGraph
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.runnables import RunnableConfig  
class Context(TypedDict):
    messages: Annotated[list, add_messages]

builder = StateGraph(Context)
builder.add_node("data_analysis", handle_data_analysis)
builder.set_entry_point("data_analysis")
builder.add_edge("data_analysis", END)

memory = MemorySaver()


def make_graph(config: RunnableConfig):  
    # 根据配置动态构建图  
    return builder.compile(checkpointer=memory)
async def main():
    """
    Main entry point for testing.
    """
    print("Starting Data Analysis Session (Deep Agent with Tools)...")
    
    config = AppSessionConfig(
        session_id="test_session_deep_006",
        workspace_base=os.path.join(BASE_DIR, "sessions")
    )
    session = DataAnalysisSession(config)
    
    # Ensure test file exists in DATA_DIR
    test_file_name = "工信局测试集.xlsx"
    
    query = f"对于属于服装零售行业类型中的单位，本年 1 - 本月零售额降低最多的单位是哪个？"
    response = await session.send_message(query)
    print(f"\n[Response]:\n{response}")
    
    session.stop()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        traceback.print_exc()
