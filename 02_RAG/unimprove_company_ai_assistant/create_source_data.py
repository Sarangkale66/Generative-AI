import warnings
warnings.filterwarnings("ignore")

import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, "data", "handbook")
DB_DIR = os.path.join(CURRENT_DIR, "chroma_db")

# document load
loader = DirectoryLoader(
    DATA_DIR,
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding":"utf-8"}
)
docs = loader.load()

# metabase => file_name
for doc in docs:
    file_name = os.path.basename(doc.metadata.get("source",""))
    doc.metadata['file_name'] = file_name

# text split
splitter = RecursiveCharacterTextSplitter( # ["\n\n","\n"," ",""]
    chunk_size=800,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)

# embedding
embeding_model = FastEmbedEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

# vector database
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeding_model,
    persist_directory=DB_DIR
)

print(f"Success! Vector database created and saved at:{DB_DIR}")