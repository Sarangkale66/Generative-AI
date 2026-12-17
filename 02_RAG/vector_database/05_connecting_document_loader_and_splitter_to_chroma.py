# ==============================================================
# Lesson 5: The Complete End-to-End RAG Ingestion Pipeline
# ==============================================================
# In this master lesson, we connect ALL 3 pieces of RAG:
#
#   1. DOCUMENT LOADER  -> Reads our 18-page Movie PDF (Interstellar)
#           ⬇
#   2. TEXT SPLITTER    -> Chops pages into bite-sized chunks
#           ⬇
#   3. CHROMADB         -> Embeds & indexes chunks for instant retrieval
#           ⬇
#   4. SEMANTIC QUERY   -> Ask questions and get exact page & chunk!
# ==============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("=" * 70)
print("🎬 THE FULL RAG PIPELINE: Document Loader ➡️ Splitter ➡️ ChromaDB")
print("=" * 70)

# --------------------------------------------------------------
# STAGE 1: DOCUMENT LOADER (Loading a 18-page Movie Guide PDF)
# --------------------------------------------------------------
# Locate the PDF in the 'public' folder
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "public", "interstellar_movie_guide.pdf")
PDF_PATH = os.path.abspath(PDF_PATH)

print(f"\n[Stage 1] Loading Document from: {PDF_PATH}")
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

print(f"✅ Document Loaded Successfully!")
print(f"   Total Pages Extracted: {len(pages)} pages")
print(f"   Page 1 Preview: {pages[0].page_content.splitlines()[0]}")
print(f"   Metadata on Page 1: {pages[0].metadata}")

# --------------------------------------------------------------
# STAGE 2: TEXT SPLITTER (Chopping 18 pages into small chunks)
# --------------------------------------------------------------
# Why do we split? Because LLMs cannot read whole 18-page PDFs at once,
# and small chunks give much higher search accuracy!
print("\n" + "-" * 70)
print("[Stage 2] Splitting 18 Pages into Chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,       # About 60-80 words per chunk
    chunk_overlap=50,     # Overlap to prevent cutting a thought in half
    separators=["\n\n", "\n", " ", ""]
)

# split_documents automatically preserves page numbers in metadata!
chunks = splitter.split_documents(pages)

print(f"✅ Splitting Complete!")
print(f"   Total Chunks Created: {len(chunks)} chunks from 18 pages")
print(f"   Sample Chunk (from Page {chunks[10].metadata.get('page', 0) + 1}):")
print(f"   \"{chunks[10].page_content[:120]}...\"")

# --------------------------------------------------------------
# STAGE 3: VECTOR DATABASE (ChromaDB)
# --------------------------------------------------------------
# We convert our chunks into vectors and save them into Chroma.
print("\n" + "-" * 70)
print("[Stage 3] Ingesting Chunks into ChromaDB Vector Store...")

client = chromadb.Client()  # In-memory client for testing
collection = client.create_collection(name="interstellar_knowledge_base")

# Prepare data required by Chroma:
# 1. 'documents': the actual text
# 2. 'metadatas': the source & page number (essential for citations!)
# 3. 'ids': unique ID for every single chunk
chunk_texts = [chunk.page_content for chunk in chunks]
chunk_metadatas = [chunk.metadata for chunk in chunks]
chunk_ids = [f"chunk_{i+1:03d}" for i in range(len(chunks))]

# Chroma embeds all chunks automatically using all-MiniLM-L6-v2!
collection.add(
    documents=chunk_texts,
    metadatas=chunk_metadatas,
    ids=chunk_ids
)

print(f"✅ Ingestion Complete! {collection.count()} chunks indexed and ready.")

# --------------------------------------------------------------
# STAGE 4: SEMANTIC SEARCH (Testing with Real Movie Questions)
# --------------------------------------------------------------
print("\n" + "-" * 70)
print("[Stage 4] Testing Retrieval with Natural Language Queries")
print("-" * 70)

# TEACHING TIP: Why Top-K (n_results > 1)?
# A single question might have background context in one chunk (e.g. Page 4: who owns the watch)
# and the actual technical answer in another chunk (e.g. Page 13: how Morse code moved the watch).
# That's why real RAG systems always retrieve Top-2 or Top-3 chunks!

test_queries = [
    ("Why does time run so slowly on the water planet near the black hole?", 1),
    ("What musical instrument did Hans Zimmer use to compose the soundtrack?", 1),
    ("How did Cooper send messages to Murph through the wristwatch?", 2),  # Retrieve Top 2!
]

for q_idx, (query, top_k) in enumerate(test_queries, 1):
    print(f"\n🔍 Query {q_idx}: \"{query}\" (Top-{top_k} results)")
    
    # Query Chroma for top_k matches
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    for rank in range(top_k):
        matched_text = results["documents"][0][rank].strip().replace("\n", " ")
        matched_page = results["metadatas"][0][rank].get("page", 0) + 1  # 1-indexed for humans
        matched_id = results["ids"][0][rank]
        distance = results["distances"][0][rank]
        
        print(f"   --- Match {rank + 1} (Rank {rank + 1}) ---")
        print(f"   🎯 Chunk ID:     {matched_id}")
        print(f"   📄 Located on:    Page {matched_page} of 18")
        print(f"   📏 Distance:      {distance:.4f}")
        print(f"   📖 Excerpt:       \"{matched_text[:200]}...\"\n")

# --------------------------------------------------------------
# SUMMARY FOR STUDENTS
# --------------------------------------------------------------
print("\n" + "=" * 70)
print("🎓 WHAT YOUR STUDENTS JUST WITNESSED:")
print("1. PyPDFLoader read a REAL 18-page document.")
print("2. TextSplitter cut it into dozens of targeted chunks.")
print("3. ChromaDB indexed every chunk with its exact page number.")
print("4. When asked natural questions, Chroma instantly located the exact page")
print("   and exact paragraph in less than 50 milliseconds!")
print("=" * 70)
