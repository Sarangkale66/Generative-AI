import warnings
warnings.filterwarnings("ignore")
import shutil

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
raw_docs = loader.load()

docs=[]

IGNORED_FILES = [
    "readme.md",
    "acknowledgement of receipt of changes.md",
    "acknowledgment of receipt.md"
]

# metabase => file_name, department, policy
for doc in raw_docs:
    source_path = doc.metadata.get("source","")
    file_name = os.path.basename(source_path)

    if file_name.lower() in IGNORED_FILES:
        continue

    rel_path = os.path.relpath(source_path, DATA_DIR)
    folder = os.path.dirname(rel_path)
    department = folder if folder else "General Company Policies"
    policy_name = os.path.splitext(file_name)[0]

    doc.metadata['file_name'] = file_name
    doc.metadata['department'] = department
    doc.metadata['policy_name'] = policy_name
    docs.append(doc)

# text split
splitter = RecursiveCharacterTextSplitter( # ["\n\n","\n"," ",""]
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

for chunk in chunks:
    dept = chunk.metadata.get("department", "Company Police")
    policy = chunk.metadata.get("policy_name", "Handbook")
    header_prefix = f"[Policy: {policy} | Department: {dept}]\n"
    chunk.page_content = header_prefix + chunk.page_content

# embedding
embeding_model = FastEmbedEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

# remove old database folder
if os.path.exists(DB_DIR):
    shutil.rmtree(DB_DIR)

# vector database
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeding_model,
    persist_directory=DB_DIR
)

print(f"Success! Vector database created and saved at:{DB_DIR}")