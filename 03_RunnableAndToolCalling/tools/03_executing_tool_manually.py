from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_groq import ChatGroq

# calculation perform karta hai
@tool
def add_number(a: int, b: int) -> int:
    """Adds two whole numbers together, Use this when the user ask to add or calculate a sum of two number"""
    return a + b

@tool
def get_current_weather(city: str) ->str:
    """Get the current weather reports for a given city"""
    return f"22ºC and sunny in {city}"

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
model_with_tools = model.bind_tools([add_number, get_current_weather])

response = model_with_tools.invoke("What is 350+470?")

tools_by_name = {
    "add_number": add_number,
    "get_current_weather": get_current_weather
}

name = response.tool_calls[0]["name"]
args = response.tool_calls[0]["args"]

selected_tool = tools_by_name[name]
result = selected_tool.invoke(args)
print(result)

print("="*100)

response = model_with_tools.invoke("say hello in hindi") 
print(response.content) # content empty nahi ayega
print(response.tool_calls)