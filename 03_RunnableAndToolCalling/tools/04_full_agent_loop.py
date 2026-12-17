from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage

# 1. Define our tool
@tool
def get_current_weather(city: str) ->str:
    """Get the current weather reports for a given city"""
    return f"22C and sunny in {city}"

tools_by_name = {
    "get_current_weather": get_current_weather
}

# 2. Setup the model with tools
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
model_with_tools = model.bind_tools([get_current_weather])

# STEP 1: User message
user_message = [HumanMessage(content="what is the weather in city nagpur maharashtra india right now?")]
ai_response = model_with_tools.invoke(user_message)
# pyrefly: ignore [bad-argument-type]
user_message.append(ai_response) # tool-calling request append inside conversation history

# STEP 2: AI decides to call a tool
tool_call = ai_response.tool_calls[0]
tool_name = tool_call["name"]
tool_args = tool_call["args"]
call_id = tool_call["id"]

# STEP 3: Execute tool in Python and create ToolMessage
function_output = tools_by_name[tool_name].invoke(tool_args)
tool_message = ToolMessage(content=str(function_output), tool_call_id=call_id)
# pyrefly: ignore [bad-argument-type]
user_message.append(tool_message)

final_response = model_with_tools.invoke(user_message)
print(final_response.content)