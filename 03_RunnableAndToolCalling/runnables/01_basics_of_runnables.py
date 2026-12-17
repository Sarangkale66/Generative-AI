from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

# runnable 1
prompt = ChatPromptTemplate.from_template("Tell me a funny 1-sentence joke about {topic}.")

# runnable 2
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

# runnable 3
parser = StrOutputParser()


chain = prompt | model | parser

# invoke
joke = chain.invoke({ "topic": "cats" })
print(joke)

# stream
for chunk in chain.stream({ "topic": "robots" }):
    print(chunk, end="", flush=True)

# batch 
questions = [
    { "topic": "coffe" },
    { "topic": "computers" },
    { "topic": "pizza" }
]

jokes = chain.batch(questions)

for i,j in enumerate(jokes):
    print(f"[{questions[i]["topic"].capitalize()} Joke]: {j.strip()}")