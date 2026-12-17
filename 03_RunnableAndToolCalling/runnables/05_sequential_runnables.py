from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
parser = StrOutputParser()

step1_prompt = ChatPromptTemplate.from_template(
    "Suggest a catchy, creative 3-word title for a story about {topic}"
)

chain_1 = step1_prompt | model | parser

step2_prompt = ChatPromptTemplate.from_template(
    "Write the first two sentences of a mystery story with this title: '{title}'"
)
chain_2 = step2_prompt | model | parser

# sequential langchain workflow
# title = chain_1.invoke({ "topic": "a haunted library" })
# sentences = chain_2.invoke({ "title": title })
# print(sentences)

# sequential runnable
full_sequential = { "title": chain_1 } | chain_2
for chunk in full_sequential.stream({ "topic": "a lost astronaut" }):
    print(chunk, end="", flush=True)