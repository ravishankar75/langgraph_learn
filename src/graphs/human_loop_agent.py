"""Human-in-loop agent with verification before tool calls."""

from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


class HumanLoopAgentState(TypedDict):
    """State for human-in-loop agent."""

    messages: list[BaseMessage]
    tool_call_pending: bool
    tool_name: str | None
    tool_input: dict[str, Any] | None
    human_approved: bool


def llm_node(state: HumanLoopAgentState, llm) -> HumanLoopAgentState:
    """LLM processing node - generates response or tool call intent."""
    print("\n--- LLM Processing ---")
    response = llm.invoke(state["messages"])

    # Add LLM response to messages
    state["messages"].append(response)

    # Check if LLM wants to call a tool (simplified for demo)
    # In production, use proper tool parsing from LLM response
    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_call = response.tool_calls[0]
        state["tool_call_pending"] = True
        state["tool_name"] = tool_call.get("name")
        state["tool_input"] = tool_call.get("args")
        print(f"LLM wants to call tool: {state['tool_name']}")
    else:
        state["tool_call_pending"] = False
        state["tool_name"] = None
        state["tool_input"] = None

    return state


def human_approval_node(state: HumanLoopAgentState) -> HumanLoopAgentState:
    """Human verification node - ask human to approve/reject tool call."""
    if not state["tool_call_pending"]:
        return state

    print("\n--- Human Verification Required ---")
    print(f"Tool: {state['tool_name']}")
    print(f"Input: {state['tool_input']}")

    # Get human input
    user_input = (
        input(f"\nApprove tool call '{state['tool_name']}'? (yes/no): ").strip().lower()
    )

    state["human_approved"] = user_input in ["yes", "y"]

    if state["human_approved"]:
        print("✓ Tool call approved by human")
    else:
        print("✗ Tool call rejected by human")

    return state


def tool_execution_node(
    state: HumanLoopAgentState, tools: dict[str, callable]
) -> HumanLoopAgentState:
    """Execute approved tool call."""
    if not state["human_approved"] or not state["tool_call_pending"]:
        return state

    print(f"\n--- Executing Tool: {state['tool_name']} ---")

    try:
        tool = tools.get(state["tool_name"])
        if tool is None:
            result = f"Error: Tool '{state['tool_name']}' not found"
        else:
            result = tool(**state["tool_input"])
            print(f"Tool result: {result}")

        # Add tool result as message
        tool_message = HumanMessage(
            content=f"Tool {state['tool_name']} returned: {result}",
            name=state["tool_name"],
        )
        state["messages"].append(tool_message)

    except Exception as e:
        error_msg = f"Tool execution error: {str(e)}"
        print(error_msg)
        state["messages"].append(HumanMessage(content=error_msg))

    # Reset tool state
    state["tool_call_pending"] = False
    state["tool_name"] = None
    state["tool_input"] = None
    state["human_approved"] = False

    return state


def should_continue_loop(state: HumanLoopAgentState) -> Literal["llm", "end"]:
    """Determine if we should continue the loop or end."""
    # Continue if we just processed a tool call, otherwise end
    if state["tool_call_pending"] and not state["human_approved"]:
        # Tool was rejected, end the conversation
        return "end"

    # Check if last message is AI message (not a tool result)
    if state["messages"] and isinstance(state["messages"][-1], AIMessage):
        # Check if AI message contains tool calls or is final response
        # For simplicity, we'll end after a complete response
        last_content = state["messages"][-1].content
        if isinstance(last_content, str) and not last_content.startswith("Tool"):
            return "end"

    # Default: end after one exchange
    return "end"


def build_human_loop_agent(llm, tools: dict[str, callable] | None = None):
    """
    Build a human-in-loop agent graph.

    Args:
        llm: Language model instance
        tools: Dictionary of tool_name -> callable

    Returns:
        Compiled StateGraph instance
    """
    if tools is None:
        tools = {}

    builder = StateGraph(HumanLoopAgentState)

    # Add nodes
    builder.add_node("llm", lambda state: llm_node(state, llm))
    builder.add_node("human_approval", human_approval_node)
    builder.add_node(
        "tool_execution",
        lambda state: tool_execution_node(state, tools),
    )

    # Define edges
    builder.add_edge(START, "llm")

    # Conditional edge: after LLM, decide to ask human or end
    def route_after_llm(state: HumanLoopAgentState) -> str:
        if state["tool_call_pending"]:
            return "human_approval"
        return END

    builder.add_conditional_edges("llm", route_after_llm)

    # After human approval
    def route_after_approval(state: HumanLoopAgentState) -> str:
        if state["human_approved"]:
            return "tool_execution"
        return END

    builder.add_conditional_edges("human_approval", route_after_approval)

    # After tool execution, go back to LLM for next step
    builder.add_edge("tool_execution", "llm")

    # Compile and return
    graph = builder.compile()
    return graph


def run_human_loop_agent(
    llm, tools: dict[str, callable] | None = None, initial_message: str = ""
):
    """
    Run the human-in-loop agent in interactive mode.

    Args:
        llm: Language model instance
        tools: Dictionary of tool_name -> callable
        initial_message: Initial user message to start with
    """
    if tools is None:
        tools = {}

    graph = build_human_loop_agent(llm, tools)

    # Initialize state with system message
    messages = [
        HumanMessage(
            content=initial_message
            or "You are a helpful assistant. Help the user with their request."
        )
    ]

    initial_state: HumanLoopAgentState = {
        "messages": messages,
        "tool_call_pending": False,
        "tool_name": None,
        "tool_input": None,
        "human_approved": False,
    }

    # Run the graph
    print("Starting Human-in-Loop Agent...\n")
    final_state = graph.invoke(initial_state)

    print("\n--- Final Output ---")
    if final_state["messages"]:
        last_message = final_state["messages"][-1]
        print(f"Agent: {last_message.content}")

    return final_state
