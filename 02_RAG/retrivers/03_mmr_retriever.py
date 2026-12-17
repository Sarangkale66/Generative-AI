import warnings
warnings.filterwarnings("ignore")
from langchain_core.documents import Document

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

documents = [
    Document(
        page_content="The iPhone 15 Pro features a lightweight aerospace-grade titanium frame with the A17 Pro chip.",
        metadata={"id": "doc1", "product": "iPhone"}
    ),
    Document(
        page_content="Apple built the iPhone 15 Pro with a durable brushed titanium exterior and powerful A17 silicon.",
        metadata={"id": "doc2", "product": "iPhone"}
    ),
    Document(
        page_content="The new iPhone 15 Pro uses a custom titanium chassis paired with the 3nm A17 bionic processor.",
        metadata={"id": "doc3", "product": "iPhone"}
    ),
    Document(
        page_content="Apple manufactures MacBook Pro laptops engineered with high-performance M3 Max silicon chips.",
        metadata={"id": "doc4", "product": "MacBook"}
    ),
    Document(
        page_content="The Apple Vision Pro is a spatial computing headset with eye tracking running visionOS.",
        metadata={"id": "doc5", "product": "Vision Pro"}
    )
]

query = "what is the lastest iphone?"

embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult":0.5
    }
)

docs = retriever.invoke(query)

for i, docs in enumerate(docs, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")