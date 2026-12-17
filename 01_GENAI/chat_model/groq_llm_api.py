from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq

model = ChatGroq(
    model="openai/gpt-oss-120b",
)

response = model.invoke("what is your name and how are you?")
print(response.content)