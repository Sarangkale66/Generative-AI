from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")

class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def chatbot(state: ChatState) -> dict:
    reply = llm.invoke(state["messages"])
    return { "messages": [reply] }

# nodes
builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot)

# edge
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)

thread_1 = { "configurable": { "thread_id": "session-1" } }
thread_2 = { "configurable": { "thread_id": "session-2" } }

# Turn 1 & Turn 2 on session-1 (Groq remembers your name!)
r1 = graph.invoke({"messages": [HumanMessage(content="Hi, my name is Saransh.")]}, config=thread_1)
print("Session 1 - Turn 1:", r1["messages"][-1].content)

r2 = graph.invoke({"messages": [HumanMessage(content="What is my name?")]}, config=thread_1)
print("Session 1 - Turn 2:", r2["messages"][-1].content)

# Separate thread_id has no memory of session-1
r3 = graph.invoke({"messages": [HumanMessage(content="What is my name?")]}, config=thread_2)
print("Session 2 - Turn 1:", r3["messages"][-1].content)