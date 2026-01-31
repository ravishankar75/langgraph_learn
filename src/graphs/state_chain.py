from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from tools.llm_setup import get_openai_chat_model


def llm_node(state: MessagesState) -> MessagesState:
    chat_model = get_openai_chat_model(False)  # Use remote OpenAI model

    result = chat_model.invoke(state["messages"])

    return {"messages": [result]}


def build_state_graph() -> StateGraph:
    builder = StateGraph(MessagesState)
    builder.add_node("llm_node", llm_node)

    # Logic
    builder.add_edge(START, "llm_node")
    builder.add_edge("llm_node", END)

    # Add memory, so that result is persisted across invocations
    graph = builder.compile(checkpointer=MemorySaver())
    return graph
