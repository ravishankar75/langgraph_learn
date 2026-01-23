from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from tools.llm_setup import get_chat_model, get_tavily_search


class CallChainState(TypedDict):
    state_message: Annotated[list, "addMessage"]


def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b


def llm_node(state: CallChainState) -> CallChainState:
    chat_model = get_chat_model()
    chat_model_with_tools = chat_model.bind_tools([multiply, get_tavily_search])
    messages = state["state_message"]
    result = chat_model_with_tools.invoke(messages)

    print("LLM Node tool processing:", result.tool_calls)
    print("LLM Node processing:", result.content)

    return {"state_message": [result]}


def build_graph() -> StateGraph:
    builder = StateGraph(CallChainState)
    builder.add_node("llm_node", llm_node)

    # Logic
    builder.add_edge(START, "llm_node")
    builder.add_edge("llm_node", END)

    # Add
    graph = builder.compile()
    return graph
