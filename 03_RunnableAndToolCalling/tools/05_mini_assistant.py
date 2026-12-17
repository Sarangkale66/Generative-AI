"""
Building a Mini AI Assistant
=======================================
Topic: An interactive mini-assistant that automatically calls tools or chats!

Simple Explanation for Beginners:
We now wrap the full loop into a simple, reusable Python function called `ask_assistant()`.
If the user asks a normal question -> AI chats normally.
If the user asks for weather or math -> AI automatically uses the tool and responds!
"""

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# 1. Define our Tools
@tool
def calculate(expression: str) -> str:
    """Calculates simple math expressions like '45 * 12' or '100 / 4'."""
    try:
        # Safe basic evaluation for numbers and math symbols
        allowed = set("0123456789+-*/. ()")
        if all(c in allowed for c in expression):
            return str(eval(expression))
        return "Error: Invalid math expression"
    except Exception as e:
        return f"Error: {e}"

@tool
def get_weather(city: str) -> str:
    """Get the current weather for any city."""
    city_lower = city.lower()
    if "nagpur" in city_lower:
        return "18°C, Cloudy"
    elif "tokyo" in city_lower:
        return "22°C, Sunny"
    else:
        return f"20°C, Pleasant in {city}"

tools_map = {
    "calculate": calculate,
    "get_weather": get_weather
}

# 2. Setup Model with Tools
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
model_with_tools = model.bind_tools([calculate, get_weather])

# 3. the assistant function
def ask_assistant(user_question: str) -> str:
    message = [HumanMessage(content=user_question)]

    response = model_with_tools.invoke(message)

    if not response.tool_calls:
        # pyrefly: ignore [bad-return]
        return response.content
    
    # pyrefly: ignore [bad-argument-type]
    message.append(response)

    for call in response.tool_calls:
        name = call["name"]
        args = call["args"]
        call_id = call["id"]

        tool_result = tools_map[name].invoke(args)

        # pyrefly: ignore [bad-argument-type]
        message.append(ToolMessage(content=str(tool_result), tool_call_id=call_id))

    final_reply = model_with_tools.invoke(message)
    # pyrefly: ignore [bad-return]
    return final_reply.content

reply1 = ask_assistant("Tell me a 1-sentence motivation quote.")
print(f"Assistant: {reply1}")

reply2 = ask_assistant("What is 48 * 25?")
print(f"Assistant: {reply2}")

reply3 = ask_assistant("What is the weather in Paris?")
print(f"Assistant: {reply3}")