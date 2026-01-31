from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools.llm_setup import get_openai_chat_model


class CallChainState(TypedDict):
    messages: Annotated[list, add_messages]


def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    print(f"Multiplying {a} and {b}")
    return a * b


def llm_node(state: CallChainState) -> CallChainState:
    chat_model = get_openai_chat_model(False)  # Use remote OpenAI model
    chat_model_with_tools = chat_model.bind_tools([multiply])
    messages = state["messages"]
    result = chat_model_with_tools.invoke(messages)

    # print("LLM Node tool processing:", result.tool_calls)
    # print("LLM Node processing:", result.content)

    return {"messages": [result]}


def build_graph() -> StateGraph:
    builder = StateGraph(CallChainState)
    builder.add_node("llm_node", llm_node)
    builder.add_node("tools", ToolNode([multiply]))

    # Logic
    builder.add_edge(START, "llm_node")
    builder.add_conditional_edges("llm_node", tools_condition)
    builder.add_edge("tools", "llm_node")

    # Add memory, so that result is persisted across invocations
    graph = builder.compile(checkpointer=MemorySaver())
    return graph
