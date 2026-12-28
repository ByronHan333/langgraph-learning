"""Command-line chatbot: the smallest useful LangGraph app.

The graph:  START -> chat -> END
"""

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from llm import default_provider, get_llm


def build_chatbot(llm):
    """Build and compile the graph."""

    # NODE: a function that takes the current state and returns an update.
    def chat_node(state: MessagesState):
        response = llm.invoke(state["messages"])
        # MessagesState appends this to the list instead of replacing it.
        return {"messages": [response]}

    # STATE: MessagesState is a dict with one field, "messages".
    workflow = StateGraph(MessagesState)
    workflow.add_node("chat", chat_node)

    # EDGES: what runs after what.
    workflow.add_edge(START, "chat")
    workflow.add_edge("chat", END)

    return workflow.compile()


def main():
    try:
        app = build_chatbot(get_llm())
    except ValueError as error:
        print(f"Setup problem: {error}")
        return

    print(f"Chat started with {default_provider()}. Type 'quit' to stop.")
    messages = []  # the bot's memory: the full conversation so far

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        try:
            result = app.invoke(
                {"messages": messages + [HumanMessage(content=user_input)]}
            )
        except Exception as error:
            print(f"Error: {error}")
            continue  # the failed message is not saved, so you can retry

        messages = result["messages"]
        print(f"AI: {messages[-1].text}")

    print("\nBye!")


if __name__ == "__main__":
    main()
