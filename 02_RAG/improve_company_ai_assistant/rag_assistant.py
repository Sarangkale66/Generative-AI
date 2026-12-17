from langchain_core.tools import retriever
import warnings
warnings.filterwarnings("ignore")
import os

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_classic.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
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

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"

# Connect LLM : fallback mechanism(Primary, Fallback)
try:
    llm = ChatGroq(model=PRIMARY_MODEL, temperature=0)
except Exception:
    llm = ChatGroq(model=FALLBACK_MODEL , temperature=0)

# mmr 
base_mmr_retriever = vector_store.as_retriever(
    search_type = 'mmr',
    search_kwargs={ "k":4, "fetch_k":8, "lambda_mult":0.5 }
)

# multiquery + contextual compression(semantic): fallback mechanism
try:
    mq_retriever = MultiQueryRetriever.from_llm(retriever=base_mmr_retriever, llm=llm)
    compressor = EmbeddingsFilter(embeddings=embeding_model, similarity_threshold=0.25)
    final_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=mq_retriever
    )
except Exception:
    final_retriever = base_mmr_retriever

# create improved enterprise prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are the official Clef Company AI Assistant, an expert on company policies, culture, and employee guidelines.

Your mission is to provide accurate, clear, and trustworthy answers to employee inquiries based EXCLUSIVELY on the provided company handbook context.

Core Directives:
1. Strict Grounding: Rely ONLY on the provided context. Never invent policies, allowances, dates, or contact info not explicitly stated.
2. Missing Information: If the context does not contain the answer, politely say:
   "I could not find that specific policy in the company handbook. Please reach out to your manager or HR for guidance."
3. Formatting & Clarity:
   - Use concise paragraphs and bullet points for lists.
   - Emphasize key numbers, limits, and deadlines in **bold** (e.g., **20 days**, **$75 per day**).
4. Tone: Professional, approachable, and supportive, reflecting Clef's transparent workplace culture.
"""
    ),
    (
        "human",
        """Context from Clef Company Handbook:
----------------------------------------
{context}
----------------------------------------

Employee Question: {question}
"""
    )
])

chat_history =[]


GREETING_WORDS = {"hi", "hii", "hello", "hey", "hola", "namaste", "good morning", "good evening", "good afternoon", "who are you", "what can you do", "help"}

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
    if query == "clear":
        chat_history.clear()
        print("chat history cleared!!!")
        continue

    cleaned = query.lower().rstrip("?!., ")
    
    if cleaned in GREETING_WORDS:
        print("\nAI: Hello! 👋 I am your Clef Company AI Assistant.")
        print("I can help you with anything in the Clef Company Handbook, including:")
        print("• Benefits & Perks (Parental Leave, Sabbaticals, Vacation, Insurance, Education)")
        print("• Employment Policies (Remote Work, Privacy, Code of Conduct, Compensation)")
        print("• Onboarding & Hiring (First Day guide, OKRs, Offer details)")
        print("• Operations & Values (Meetings, Budgeting, Core Values)\n")
        print("What would you like to know?")
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content="Hello! 👋 I am your Clef Company AI Assistant."))
        continue
    
    if len(chat_history) > 0:
        history_text = "\n".join([
            f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
            for m in chat_history[-4:]
        ])

        rewrite_prompt = (
            f"Here is recent conversation history:\n{history_text}\n\n"
            f"Rewrite this user question so it is a standalone question that mentions the main topic:\n"
            f"Question: {query}\n"
            f"Standalone Question:"
        )
        try:
            # pyrefly: ignore [missing-attribute]
            search_query = llm.invoke(rewrite_prompt).content.rstrip()
        except Exception:
            search_query = query
    else:
        search_query = query

    # info retrieve (fallback mechanism)
    try:
        docs = final_retriever.invoke(search_query)
        if not docs:
            docs = base_mmr_retriever.invoke(search_query)
    except Exception:
        docs = base_mmr_retriever.invoke(search_query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_promt = prompt.invoke({
        "context": context,
        "question": query
    })

    # exception handling
    try:
        response = llm.invoke(final_promt)
        # pyrefly: ignore [missing-attribute]
        answer =  response.content.rstrip()
    except Exception as e:
        try:
            # fallback model
            fallback_llm = ChatGroq(model=FALLBACK_MODEL, temperature=0)
            # pyrefly: ignore [missing-attribute]
            answer =  fallback_llm.invoke(final_promt).content.rstrip()
        except Exception:
            answer = "\nNotice network connection issue please check the internet"

    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=answer))
    
    source_names = []
    for doc in docs:
        policy = doc.metadata.get("policy_name")
        dept = doc.metadata.get("department")
        if policy and dept:
            source_names.append(f"{policy} ({dept})")
        elif policy:
            source_names.append(f"{policy}")

         
    unique_source = list(dict.fromkeys(source_names))
    source_text = ""
    if unique_source:
        source_text = f"\n\n **Sources:** { ", ".join(unique_source[:3]) }"

    print(f"\n AI: {answer}{source_text}")