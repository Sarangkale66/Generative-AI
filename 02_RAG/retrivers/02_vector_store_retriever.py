import warnings
warnings.filterwarnings("ignore")

from langchain_core.documents import Document

from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

sample_docs = [
    Document(
        page_content="Supervised learning trains models on labeled datasets with input-output pairs.",
        metadata={"category": "Machine Learning", "source": "ml_guide.txt"}
    ),
    Document(
        page_content="Unsupervised learning finds hidden patterns and clusters in unlabeled data without guidance.",
        metadata={"category": "Machine Learning", "source": "ml_guide.txt"}
    ),
    Document(
        page_content="Reinforcement learning uses reward signals and punishments to train autonomous agents.",
        metadata={"category": "Machine Learning", "source": "ml_guide.txt"}
    ),
    Document(
        page_content="The human cardiovascular system circulates oxygenated blood through arteries and veins.",
        metadata={"category": "Biology", "source": "bio_notes.txt"}
    ),
    Document(
        page_content="Chloroplasts perform photosynthesis, converting solar light into chemical glucose in plants.",
        metadata={"category": "Biology", "source": "bio_notes.txt"}
    )
]

query = "How do AI agents learn from rewards and trial-and-error?"

embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma.from_documents(
    documents=sample_docs,
    embedding=embeddings
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

docs = retriever.invoke(query)

for i, docs in enumerate(docs, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")
