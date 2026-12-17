from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
parser = StrOutputParser()

# A simple answer-generating chain
answer_prompt = ChatPromptTemplate.from_template("Answer this question in 1 sentence: {question}")
answer_chain = answer_prompt | model | parser

complete_chain = RunnablePassthrough.assign(
  answer = answer_chain
)

result = complete_chain.invoke({"question":"why is the sky blue?"})
print(result["question"])
print(result["answer"])