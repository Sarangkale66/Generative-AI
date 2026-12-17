import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.documents import Document

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from langchain_classic.retrievers import MultiQueryRetriever

documents = [
    Document(
        page_content="Use PyPy JIT compilation and vectorized NumPy operations to dramatically increase CPU calculation speed.",
        metadata={"id": "doc1", "topic": "CPU"}
    ),
    Document(
        page_content="Profile memory leaks using tracemalloc and replace large lists with Python generators to save RAM.",
        metadata={"id": "doc2", "topic": "Memory"}
    ),
    Document(
        page_content="Python's GIL restricts CPU threads; use the multiprocessing module or ProcessPoolExecutor for parallelism.",
        metadata={"id": "doc3", "topic": "Parallelism"}
    ),
    Document(
        page_content="Asyncio and non-blocking network sockets prevent web servers from freezing during external API calls.",
        metadata={"id": "doc4", "topic": "Async I/O"}
    ),
]


ambiguous_query = "how to make code fast"

llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)

base_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

final_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

docs = final_retriever.invoke(ambiguous_query)

for i, docs in enumerate(docs, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")