from urllib3 import response
from langchain_core.tools import retriever
import warnings
warnings.filterwarnings("ignore")
import os

from dotenv import load_dotenv
load_dotenv()

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(CURRENT_DIR, "chroma_db")

# embedding model 
embeding_model = FastEmbedEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

# vector store 
vector_store = Chroma(
    embedding_function=embeding_model,
    persist_directory=DB_DIR
)

retriever = vector_store.as_retriever(
    search_type = 'similarity',
    search_kwargs={ "k":3 }
)

# Connect LLM
llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)

# create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful Company AI Assistant.

Use ONLY the provided context from our company handbook to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the handbook."
"""
    ),
    (
        "human",
        """Context:
{context}

Question:
{question}
"""
    )
])

print("Clef Company AI Assistant")
print("RAG system created.")
print("press 0 exit.")
print("="*50)

while True:
    query = input("\nYou: ").strip()
    if not query:
        continue
    if query == "0" or query.lower() in ["exit", "quit"]:
        print("Good Bye")
        break

    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_promt = prompt.invoke({
        "context": context,
        "question": query
    })

    # exception handling
    try:
        response = llm.invoke(final_promt)
        print("\nAI:", {response.content})
    except Exception as e:
        print("\nNotice network connection issue please check the internet")
        for doc in docs:
            print(f"- {doc.page_content[:150].strip()} -")

    # pyrefly: ignore [not-a-type]
    sources = list(set([doc.metadata.get("file_name", "Handbook") for doc in docs]))
    # pyrefly: ignore [no-matching-overload]
    print(f"\n [Sources: { ", ".join(sources)}]")