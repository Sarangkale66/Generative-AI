import operator
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")

class ReducerState(TypedDict):
    latest_step: str
    logs: Annotated[list[str], operator.add]
    messages: Annotated[list[AnyMessage], add_messages]

def node_a(state: ReducerState) -> dict:
    reply = llm.invoke("Give 1 short fun fact about Python.")
    return {
        "latest_step": "Node A",
        "logs": ["Node A ran"],
        "messages": [reply],
    }


def node_b(state: ReducerState) -> dict:
    reply = llm.invoke("Give 1 short fun fact about AI graphs.")
    return {
        "latest_step": "Node B",
        "logs": ["Node B ran"],
        "messages": [reply],
    }

builder = StateGraph(ReducerState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()

result = graph.invoke({
    "latest_step": "init",
    "logs": ["Started"],
    "messages": [HumanMessage(content="Share two quick facts!")],
})

print("latest_step (overwritten):", result["latest_step"])
print("logs (accumulated):       ", result["logs"])
print("\nmessages (add_messages):")
for m in result["messages"]:
    print(f"  [{m.type}] {m.content}")