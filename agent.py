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

import pymysql
from pymysql.cursors import DictCursor

# Configuration
os.environ["OPENAI_API_BASE"] = "http://10.1.30.1:18080/v1"
os.environ["OPENAI_API_KEY"] = "dummy"

# Database Configuration
DB_HOST = os.getenv("DB_HOST", "10.0.101.76")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "Clypg@1357!!!")
DB_PORT = int(os.getenv("DB_PORT", 3306))
DB_NAME = "writing_structured_data"

# Default Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "cache")


def get_db_connection():
    """Create a database connection."""
    return pymysql.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        port=DB_PORT,
        database=DB_NAME,
        cursorclass=DictCursor
    )


def get_all_tables() -> str:
    """
    Show all tables in the database.
    
    Returns:
        A list of table names.
    """
    try:
        conn = get_db_connection()
        with conn.cursor() as cursor:
            cursor.execute(f"SHOW TABLES FROM {DB_NAME}")
            tables = cursor.fetchall()
            # Extract table names from the result dicts
            table_names = [list(row.values())[0] for row in tables]
            return f"Tables in {DB_NAME}:\n" + "\n".join(table_names)
    except Exception as e:
        return f"Error fetching tables: {str(e)}"
    finally:
        if 'conn' in locals() and conn.open:
            conn.close()


def get_table_definition(table_name: str) -> str:
    """
    Get the CREATE TABLE statement for a specific table.
    
    Args:
        table_name: The name of the table.
        
    Returns:
        The CREATE TABLE statement.
    """
    try:
        conn = get_db_connection()
        with conn.cursor() as cursor:
            # Validate table name to prevent SQL injection (basic check)
            if not table_name.isidentifier() and not table_name.replace('.', '').isidentifier():
                 return f"Error: Invalid table name '{table_name}'"

            cursor.execute(f"SHOW CREATE TABLE {DB_NAME}.{table_name}")
            result = cursor.fetchone()
            if result:
                return f"Table Definition for '{table_name}':\n{result['Create Table']}"
            return f"Table '{table_name}' not found."
    except Exception as e:
        return f"Error fetching table definition: {str(e)}"
    finally:
        if 'conn' in locals() and conn.open:
            conn.close()


def run_sql_query(query: str) -> str:
    """
    Execute a SQL query and return the results.
    
    Args:
        query: The SQL query to execute.
        
    Returns:
        The query results as a formatted string or markdown table.
    """
    try:
        # Basic safety check - only allow SELECT for analysis
        if not query.strip().upper().startswith("SELECT") and not query.strip().upper().startswith("SHOW") and not query.strip().upper().startswith("DESCRIBE"):
             return "Error: Only SELECT, SHOW, and DESCRIBE queries are allowed for analysis."

        conn = get_db_connection()
        with conn.cursor() as cursor:
            cursor.execute(query)
            results = cursor.fetchall()
            
            if not results:
                return "Query executed successfully. No results returned."
                
            df = pd.DataFrame(results)
            return df.to_markdown(index=False)
    except Exception as e:
        return f"Error executing SQL query: {str(e)}"
    finally:
        if 'conn' in locals() and conn.open:
            conn.close()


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
        
        system_prompt = """你是一个数据分析智能体。你可以访问 MySQL 数据库来回答用户的问题。
        
        
        请遵循以下分析流程：
        指令：使用 `write_todos` 工具来规划和跟踪以下步骤。随着进展更新待办事项列表的状态。
        1. 理解用户的问题，并使用 `write_todos` 进行拆解。
        2. 使用 `get_all_tables` 识别相关表，并使用 `get_table_definition` 获取其详细信息。
        3. 分析表结构，特别是 COMMENT（注释），以决定是使用单表查询还是多表关联查询。
        4. 使用 `run_sql_query` 构建并执行 SQL 查询以获取结果。
        5. 分析结果并向用户提供总结。
        """
        
        # Create the agent
        self.agent = create_deep_agent(
            model=self.model,
            backend=self.backend,
            tools=[get_all_tables, get_table_definition, run_sql_query, run_shell_command],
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

    async def send_message(self, message: str, files: Optional[List[Dict]] = None):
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

        
        # Run the agent using ainvoke
        result = await self.agent.ainvoke(inputs)

        return result["messages"]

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
        "messages": state["messages"] + response_text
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
    return builder.compile()
async def main():
    """
    Main entry point for testing.
    """
    print("Starting Data Analysis Session (Deep Agent with Database Tools)...")
    
    config = AppSessionConfig(
        session_id="test_session_db_001",
        workspace_base=os.path.join(BASE_DIR, "sessions")
    )
    session = DataAnalysisSession(config)
    
    # Test query
    query = "Show me the tables in the database and tell me what columns are in the first table."
    response = await session.send_message(query)
    print(f"\n[Response]:\n{response}")
    
    session.stop()

# langgraph dev --host 0.0.0.0 --port 22204 
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        traceback.print_exc()
