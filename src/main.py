from langchain.messages import HumanMessage, SystemMessage

from graphs.call_chain import build_graph as build_call_chain_graph
from graphs.human_loop_agent import run_human_loop_agent
from graphs.simplegraph import build_graph
from graphs.state_chain import build_state_graph


from tools.llm_setup import (
    get_openai_chat_model,
    get_tavily_search,
    init_environment,
)


def main():
    init_environment()

    # chat_model = get_openai_chat_model(False)

    # messages = [
    #     SystemMessage(content="You're a helpful assistant"),
    #     HumanMessage(content="What is Agentic AI?"),
    # ]

    # ai_msg = chat_model.invoke(messages)
    # print("AI Response:", ai_msg.content)

    tavily_search = get_tavily_search()

    # data = tavily_search.invoke({"query": "What is LangGraph?"})
    # search_docs = data.get("results", data)

    # print("Tavily Search Results:", search_docs)

    # simple_graph_example = build_graph()
    # result = simple_graph_example.invoke(
    #     {"graph_data": "I am Ravishankar", "node_path": ""}
    # )
    # print("Graph Result:", result)

    # call_chain = build_call_chain_graph()

    # # Specify a thread
    # thread_id = {"configurable": {"thread_id": "1"}}

    # llm_messages = [SystemMessage(content="You're a helpful assistant")]
    # llm_messages.append(HumanMessage(content="What is LLM?"))

    # # call_chain.invoke({"messages": llm_messages}, config=thread_id)
    # for event in call_chain.stream(
    #     {"messages": llm_messages},
    #     thread_id,
    #     stream_mode="values",
    # ):
    #     for m in event["messages"]:
    #         m.pretty_print()

    # llm_messages = [HumanMessage(content="What is Agentic AI?")]
    # # call_chain.invoke({"messages": llm_messages}, config=thread_id)
    # for chunk in call_chain.stream(
    #     {"messages": llm_messages},
    #     thread_id,
    #     stream_mode="updates",
    # ):
    #     print("---- Chunk ----", chunk)

    # llm_messages = HumanMessage(
    #     content="What is 5 multiplied by 3?, Calculate it, using tool"
    # )
    # call_chain.invoke({"messages": llm_messages}, config=thread_id)

    # llm_messages = HumanMessage(content="Multiply that by 3, using tool")

    # result = call_chain.invoke({"messages": llm_messages}, config=thread_id)

    # for msg in result["messages"]:
    #     msg.pretty_print()

    # llm_messages = [SystemMessage(content="You're a helpful assistant")]
    # llm_messages.append(HumanMessage(content="What is LLM?"))

    # state_chain = build_state_graph()

    # result = state_chain.invoke({"messages": llm_messages}, config=thread_id)

    # for msg in result["messages"]:
    #     msg.pretty_print()

    # print("\n--- Second Invocation to test state persistence ---\n")

    # llm_messages = [HumanMessage(content="What is Agentic AI?")]

    # result = state_chain.invoke({"messages": llm_messages}, config=thread_id)

    # for msg in result["messages"]:
    #     msg.pretty_print()

    llm = get_openai_chat_model(False)
    tools = {"search": tavily_search}
    run_human_loop_agent(
        llm, tools, initial_message="Search for Python tutorials using tools"
    )


if __name__ == "__main__":
    main()
