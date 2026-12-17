import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.documents import Document

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import (
    LLMChainExtractor,
    EmbeddingsFilter,
    DocumentCompressorPipeline
)
from langchain_text_splitters import CharacterTextSplitter


noisy_documents = [
    Document(
        page_content=(
            "The corporate office building is open Monday to Friday from 7 AM to 9 PM. "
            "All employees must display their blue security badge at the entrance gate. "
            "Employees working from office are expected to follow a smart casual dress code on weekdays. "
            "Free parking is available in Lot B for electric and hybrid vehicles. "
            "Full-time remote engineers receive an annual home-office stipend of $1,500 for equipment and high-speed internet. "
            "Visitors must sign an NDA at the front desk before entering conference rooms."
        ),
        metadata={"source": "office_handbook.pdf", "page": 4}
    ),
    Document(
        page_content=(
            "Company equipment must be returned within 14 days of resignation. "
            "The IT department provides MacBook Pro or Dell XPS laptops to all technical staff. "
            "Lost keycards require a $25 replacement fee deducted from the next paycheck."
        ),
        metadata={"source": "it_policies.pdf", "page": 9}
    )
]


query = "What is the annual home office stipend amount for remote workers?"

llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(
    documents=noisy_documents,
    embedding=embeddings
)

base_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

final_retriver = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=LLMChainExtractor.from_llm(llm=llm)
)

without_compression = base_retriever.invoke(query)

print("-----------------Without-LLM-Compressor--------------")

for i, docs in enumerate(without_compression, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")

print("-----------------With-LLM-Compressor--------------")

with_compression = final_retriver.invoke(query)
for i, docs in enumerate(with_compression, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")

print("-----------------With-Semantic-Compressor (EmbeddingsFilter)--------------")

# Semantic Compression: Breaks text into sentences + uses EmbeddingsFilter
# (0 LLM Tokens used! Runs locally on CPU via Embeddings)
splitter = CharacterTextSplitter(chunk_size=150, chunk_overlap=0, separator=". ")
embeddings_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.35)
pipeline_compressor = DocumentCompressorPipeline(transformers=[splitter, embeddings_filter])

semantic_retriever = ContextualCompressionRetriever(
    base_compressor=pipeline_compressor,
    base_retriever=base_retriever
)

with_semantic_compression = semantic_retriever.invoke(query)
for i, docs in enumerate(with_semantic_compression, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")
