from typing import Annotated, Literal, TypedDict
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

@tool
def multiple(a:int, b:int) -> int:
    """Multiply Two Integers together"""
    print("multiply tool called!!!")
    return a*b

@tool
def get_whether(city: str) -> str:
    """Get the current weather for a city"""
    return f"It is 26C and sunny in {city}"

tools = [multiple, get_whether]

# llm with tools
llm_with_tools = llm.bind_tools(tools)


# state 
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

# nodes
def agent_node(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def route_after_agent(state: AgentState) -> Literal["tools","__end__"]:
    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"
    return END

# nodes register
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

# edges
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent)
builder.add_edge("tools", "agent")

# build the graph
graph = builder.compile()

result = graph.invoke({
    "messages": [
        SystemMessage(content="Always use the provided tools for multiplication and weather queries. Do not calculate or guess on your own."),
        HumanMessage(content="What is 6 * 7?"),
    ]
})

for msg in result["messages"]:
    print(f"[{msg.type.upper()}] {msg.content or msg.tool_calls}")