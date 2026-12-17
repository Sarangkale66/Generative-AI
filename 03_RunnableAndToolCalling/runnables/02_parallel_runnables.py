from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
parser = StrOutputParser()


pros_prompt = ChatPromptTemplate.from_template("List 2 main advantages (pros) of {item} in bullet points.")
chain_1 = pros_prompt | model | parser # chain1

cons_prompt = ChatPromptTemplate.from_template("List 2 main disadvantages (cons) of {item} in bullet points.")
chain_2 = cons_prompt | model | parser # chain2

parallel_chain = RunnableParallel({
    "pros": chain_1,
    "cons": chain_2
})

result = parallel_chain.invoke({ "item":"Remote Jobs" })
print(result["pros"].strip())
print("="*50)
print(result["cons"].strip())