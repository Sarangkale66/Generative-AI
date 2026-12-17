from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

# state 
class TicketState(TypedDict):
    message: str
    category: str
    response: str

# nodes
def classify_ticket(state: TicketState) -> dict:
    prompt = (
        f"Classify this support message as 'billing or 'tech"
        f"Reply with only one word. \nMessage: {state["message"]}"
    )
    category = llm.invoke(prompt).content.strip().lower()
    category = "billing" if "billing" in category else "tech"
    print( "Classify Category:", category)
    return { "category": category }

def handle_tech(state: TicketState) -> dict:
    reply = llm.invoke(
        f"You are a Tech Support agent. Reply briefly to: {state["message"]}"
    ).content
    return { "response": reply }

def handle_billing(state: TicketState) -> dict:
    reply = llm.invoke(
        f"You are a Billing Support agent. Reply briefly to: {state["message"]}"
    ).content
    return { "response": reply }

def route_ticket(state: TicketState) -> Literal["handle_billing", "handle_tech"]:
    if state["category"] == "billing":
        return "handle_billing"
    return "handle_tech"

# nodes register
builder = StateGraph(TicketState)
builder.add_node("classify_ticket", classify_ticket)
builder.add_node("handle_tech", handle_tech)
builder.add_node("handle_billing", handle_billing)

# edges
builder.add_edge(START, "classify_ticket")
builder.add_conditional_edges( # conditional edge
    "classify_ticket",
    route_ticket,
    {
        "handle_tech":"handle_tech",
        "handle_billing": "handle_billing"
    }
)
builder.add_edge("handle_tech", END)
builder.add_edge("handle_billing", END)

# build the graph
graph = builder.compile()

for msg in [
    "I need a refund for my last invoice",
    "My app craches with a 500 error"
]:
    print(f"\n User:", msg)
    for chunk in graph.stream({
        "message":msg,
        "category": "",
        "response": ""
    }, stream_mode="values"):
        for node_name, update in chunk.items():
            print(f"[{node_name}] -> {update}")