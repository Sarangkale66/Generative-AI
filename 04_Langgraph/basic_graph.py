from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

# Graph state (topic, question, answer, is_valid)
class QAState(TypedDict):
    topic: str
    question: str
    answer: str
    is_valid: bool

# StateGraph
graph_builder = StateGraph(QAState)

# nodes 
def generate_question(state: QAState):
    response = llm.invoke(f"Ask one simple question about topic {state["topic"]}")
    return { "question": response.content }

def generate_answer(state: QAState):
    response = llm.invoke(f"Answer this simply: {state['question']}")
    return { "answer": response.content }

def validate_answer(state: QAState):
    prompt = (
        f"Question: {state["question"]}\n"
        f"Answer: {state["answer"]}\n"
        "Is this answer correct? Reply only YES or NO"
    )
    response = llm.invoke(prompt)
    is_valid = "YES" in response.content.upper() # "true" or "false"
    return { "is_valid": is_valid }

# register the nodes
graph_builder.add_node("GENERATE_QUESTION", generate_question)
graph_builder.add_node("GENERATE_ANSWER", generate_answer)
graph_builder.add_node("VALIDATE_ANSWER", validate_answer)

# connect nodes with edges
graph_builder.add_edge(START, "GENERATE_QUESTION")
graph_builder.add_edge("GENERATE_QUESTION", "GENERATE_ANSWER")
graph_builder.add_edge("GENERATE_ANSWER", "VALIDATE_ANSWER")
graph_builder.add_edge("VALIDATE_ANSWER", END)

# Complie the graph
graph = graph_builder.compile()

# invoke the graph
result = graph.invoke({
    "topic": "LangGraph",
    "question": "",
    "answer": "",
    "is_valid": False
})

print("question:", result["question"])
print("answer:", result["answer"])
print("is_valid:", result["is_valid"])