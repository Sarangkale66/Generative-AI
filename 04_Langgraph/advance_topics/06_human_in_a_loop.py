from typing import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")

# State
class ApprovalState(TypedDict):
    task: str
    draft_email: str
    approved: bool
    status: str

# nodes
def draft_email(state: ApprovalState) -> dict:
    draft = llm.invoke(f"Write a 2-sentence professional email for the task: {state["task"]}").content.strip()
    print("f[draft_email]\n\n", draft)
    return { "draft_email": draft, "status": "pending_approval" }

def human_approval(state: ApprovalState) -> dict:
    descision = interrupt({
        "question": "Approve sending this email?",
        "draft": state["draft_email"]
    })

    approved = bool(descision.get("approved", False))
    print(f"[human_approval] approved={approved}")
    return { "approved": approved }

def send_email(state: ApprovalState) -> dict:
    if state["approved"]:
        msg = "Email sent!"
    else:
        msg = "Email Cancelled by human"

    print(f"[send_email] {msg}")
    return { "status": msg }

builder = StateGraph(ApprovalState)

# node register
builder.add_node("draft", draft_email)
builder.add_node("approve", human_approval)
builder.add_node("send", send_email)

# edge
builder.add_edge(START, "draft")
builder.add_edge("draft", "approve")
builder.add_edge("approve", "send")
builder.add_edge("send", END)

# compile
graph = builder.compile(checkpointer=MemorySaver())

config = { "configurable": { "thread_id": "session-1" } }

# invoke
paused = graph.invoke({
    "task": "Follow up on $500 invoice", 
    "draft_email": "", 
    "approved": False, 
    "status": ""
}, config=config)

print("either yes or no")
user_ans =  input().strip().lower()
resumed = graph.invoke(
    Command(resume={
        "approved": user_ans in { "yes", "y" }
    }), config=config)

print("\n Final Status:", resumed["status"])