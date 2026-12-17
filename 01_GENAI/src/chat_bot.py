from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

# short term memory
conversation_history = [
    SystemMessage("""
    you are a teaching assitant and you have to answer everything in simple short 
    and single sentence
    """)
]

while True:
    query = input("user: ")
    if query == "exit()":
        break
    conversation_history.append(HumanMessage(content=query))
    response = model.invoke(conversation_history)
    text = response.content
    conversation_history.append(AIMessage(content=text))
    print("bot: ", text)

print(conversation_history)