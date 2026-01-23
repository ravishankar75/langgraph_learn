from random import random

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


class AgentState(TypedDict):
    graph_data: str
    node_path: str


def node_1(state: AgentState) -> AgentState:
    print("Node 1 processing")
    state["graph_data"] += " I am"
    state["node_path"] += " node_1"
    return state


def node_2(state: AgentState) -> AgentState:
    print("Node 2 processing")
    state["graph_data"] += " Happy!!"
    state["node_path"] += " node_2"
    return state


def node_3(state: AgentState) -> AgentState:
    print("Node 3 processing")
    state["graph_data"] += " Sad!"
    state["node_path"] += " node_3"
    return state


def decide_mood(state: AgentState) -> str:
    if random() > 0.5:
        return "node_2"
    else:
        return "node_3"


def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)
    builder.add_node("node_1", node_1)
    builder.add_node("node_2", node_2)
    builder.add_node("node_3", node_3)

    # Logic
    builder.add_edge(START, "node_1")
    builder.add_conditional_edges("node_1", decide_mood)
    builder.add_edge("node_2", END)
    builder.add_edge("node_3", END)

    # Add
    graph = builder.compile()
    return graph
