from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

# state 
class ReviewState(TypedDict):
    topic: str
    draft: str
    attempts: int
    feedback: str

# nodes
def draft_answer(state: ReviewState) -> dict:
    attempt = state["attempts"] + 1
    prompt = f"Explain '{state["topic"]}' in 2 simple sentences."
    if state["feedback"]:
        prompt += f"\nImprove based on this feedback: {state['feedback']}"
    draft = llm.invoke(prompt).content.strip()
    print(f"draft:", draft , " attempt:", attempt)
    return { "draft": draft, "attempts": attempt }

def review_answer(state: ReviewState) -> dict:
    prompt = (
        f"Review this explanation of '{state["topic"]}': \n{state['draft']}\n\n"
        "if it is clear and accurate, reply only 'PASS'."
        "Otherwise, give 1 short sentence of feedback"
    )
    feedback = llm.invoke(prompt).content.strip()
    print(f"[review] {feedback}")
    return { "feedback": feedback }

def should_continue(state: ReviewState) -> Literal["retry", "finish"]:
    if "PASS" in state["feedback"].upper() or state["attempts"] >=3:
        return "finish"
    return "retry"

# nodes register
builder = StateGraph(ReviewState)
builder.add_node("draft", draft_answer)
builder.add_node("review", review_answer)

# edges
builder.add_edge(START, "draft")
builder.add_edge("draft", "review")

builder.add_conditional_edges( # conditional edge
    "review",
    should_continue,
    {
        "retry": "draft",
        "finish": END
    }
)

# build the graph
graph = builder.compile()

result = graph.invoke({
    "topic": "LangGraph Cycles",
    "draft": "",
    "attempts": 0,
    "feedback": ""
})
print("\n --- Final Draft ---")
print("Result:", result["draft"])