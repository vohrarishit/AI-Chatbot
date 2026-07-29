from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
import aiosqlite
import requests
import asyncio
import threading
import os

load_dotenv()

# ----------------------------------------------------
# Dedicated Async Event Loop
# ----------------------------------------------------

_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(
    target=_ASYNC_LOOP.run_forever,
    daemon=True
)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    return _submit_async(coro)


# ----------------------------------------------------
# LLM (Groq)
# ----------------------------------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# ----------------------------------------------------
# Tools
# ----------------------------------------------------

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price from Alpha Vantage.

    Example:
    AAPL
    TSLA
    MSFT
    """

    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        f"&apikey=05ATOZH79OF5AKPI"
    )

    try:
        response = requests.get(url)
        response.raise_for_status()
        return response.json()

    except Exception as e:
        return {"error": str(e)}


# ----------------------------------------------------
# MCP Client
# ----------------------------------------------------

client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": "python",      # Windows
            "args": [
                r"C:\Users\HP\Desktop\mcp-math-server\main.py"
            ],
        },

        "expense": {
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        },
    }
)


import traceback

def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        traceback.print_exc()
        raise

mcp_tools = load_mcp_tools()

tools = [
    search_tool,
    get_stock_price,
    *mcp_tools,
]

llm_with_tools = llm.bind_tools(tools) if tools else llm


# ----------------------------------------------------
# State
# ----------------------------------------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ----------------------------------------------------
# Chat Node
# ----------------------------------------------------

async def chat_node(state: ChatState):
    messages = state["messages"]

    response = await llm_with_tools.ainvoke(messages)

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools) if tools else None


# ----------------------------------------------------
# Async Checkpointer
# ----------------------------------------------------

async def _init_checkpointer():
    conn = await aiosqlite.connect("chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())


# ----------------------------------------------------
# Graph
# ----------------------------------------------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")

if tool_node:

    graph.add_node("tools", tool_node)

    graph.add_conditional_edges(
        "chat_node",
        tools_condition
    )

    graph.add_edge(
        "tools",
        "chat_node"
    )

else:

    graph.add_edge(
        "chat_node",
        END
    )


chatbot = graph.compile(
    checkpointer=checkpointer
)


# ----------------------------------------------------
# Retrieve Threads
# ----------------------------------------------------

async def _alist_threads():
    threads = set()

    async for checkpoint in checkpointer.alist(None):
        threads.add(
            checkpoint.config["configurable"]["thread_id"]
        )

    return list(threads)


def retrieve_all_threads():
    return run_async(_alist_threads())