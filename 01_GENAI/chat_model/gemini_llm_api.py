# load your env's from .env file
from dotenv import load_dotenv
load_dotenv()

# import langchain google llm model
from langchain_google_genai import ChatGoogleGenerativeAI 

model = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen"
)

response = model.invoke("what is your name?")
print(response.content)