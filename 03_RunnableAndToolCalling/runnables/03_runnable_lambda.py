from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
parser = StrOutputParser()

def add_star_border(text: str) -> str:
    border = "*" * 50
    return f"\n{border}\n{text}\n{border}"

custom_formatter = RunnableLambda(add_star_border)

prompt = ChatPromptTemplate.from_template("Translate this phrase to French: {phrase}")
chain_1 = prompt | model | parser | custom_formatter

result = chain_1.invoke({"phrase":"Hello! how are you my friend?"})
print(result)
