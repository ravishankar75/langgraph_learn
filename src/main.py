from langchain.messages import HumanMessage, SystemMessage

from graphs.call_chain import build_graph as build_call_chain_graph
from graphs.simplegraph import build_graph
from tools.llm_setup import (
    get_openai_chat_model,
    get_tavily_search,
    init_environment,
)


def main():
    print("Hello from langgraph-learn!")

    init_environment()

    # chat_model = get_openai_chat_model()

    # messages = [
    #     SystemMessage(content="You're a helpful assistant"),
    #     HumanMessage(content="What is Agentic AI?"),
    # ]

    # ai_msg = chat_model.invoke(messages)
    # print("AI Response:", ai_msg.content)

    # tavily_search = get_tavily_search()

    # data = tavily_search.invoke({"query": "What is LangGraph?"})
    # search_docs = data.get("results", data)

    # print("Tavily Search Results:", search_docs)

    simple_graph_example = build_graph()
    result = simple_graph_example.invoke(
        {"graph_data": "I am Ravishankar", "node_path": ""}
    )
    print("Graph Result:", result)

    call_chain = build_call_chain_graph()

    # Specify a thread
    thread_id = {"configurable": {"thread_id": "1"}}

    call_chain.invoke(
        {
            "messages": [
                HumanMessage(
                    content="What is 5 multiplied by 3?, Calculate it, using tool"
                )
            ]
        },
        config=thread_id,
    )

    # Second call

    call_chain.invoke(
        {"messages": [HumanMessage(content="Multiply that by 3, using tool")]},
        config=thread_id,
    )


if __name__ == "__main__":
    main()
