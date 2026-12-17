# ==============================================================
# Lesson 3: Saving to Disk (Persistent ChromaDB)
# ==============================================================
# In Lesson 2, client = chromadb.Client() kept data in RAM.
# When the script ended, the database was deleted.
#
# In Real Life / Production:
# You want to save vectors to a folder on your computer so they
# persist permanently!
#
# Solution: chromadb.PersistentClient(path="./my_chroma_db")
# ==============================================================

import os
import chromadb

# Store the database folder inside this directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIRECTORY = os.path.join(SCRIPT_DIR, "my_local_chroma_db")

print("=" * 60)
print("ChromaDB Persistence: Saving and Reloading from Disk")
print("=" * 60)

# --------------------------------------------------------------
# STEP 1: Connect to a Persistent Directory
# --------------------------------------------------------------
# If the directory doesn't exist, Chroma creates it automatically.
# Inside this folder, Chroma uses SQLite + DuckDB/Parquet to store data.
client = chromadb.PersistentClient(path=DB_DIRECTORY)
print(f"Connected to persistent storage at: '{DB_DIRECTORY}'")

# --------------------------------------------------------------
# STEP 2: Use get_or_create_collection
# --------------------------------------------------------------
# 'get_or_create_collection' is very safe:
# - If the collection exists from an earlier run, it loads it!
# - If it does not exist, it creates a new one!
collection = client.get_or_create_collection(name="course_syllabus")

# Check how many documents already exist in this collection
current_count = collection.count()
print(f"Current documents in collection: {current_count}")

# --------------------------------------------------------------
# STEP 3: Add documents ONLY IF the collection is empty
# --------------------------------------------------------------
if current_count == 0:
    print("\nCollection is empty. Adding course modules for the first time...")
    
    syllabus_modules = [
        "Module 1: Introduction to Generative AI, LLMs, and Prompt Engineering.",
        "Module 2: Document Loaders (PDF, TXT, CSV, Web scraping with LangChain).",
        "Module 3: Text Splitters and Chunking strategies for RAG systems.",
        "Module 4: Vector Databases and Similarity Search using ChromaDB.",
        "Module 5: End-to-End RAG Application with LangChain and Chat Models."
    ]
    
    module_ids = ["mod_1", "mod_2", "mod_3", "mod_4", "mod_5"]
    
    collection.add(
        documents=syllabus_modules,
        ids=module_ids
    )
    print(f"Successfully added {len(syllabus_modules)} modules and saved to disk!")
else:
    print("\nData was already saved on disk from a previous run! Skipping insertion.")

# --------------------------------------------------------------
# STEP 4: Query the persistent collection
# --------------------------------------------------------------
query = "Which lesson teaches how to divide big documents into small pieces?"
print(f"\nUser Query: '{query}'")

results = collection.query(
    query_texts=[query],
    n_results=1
)

matched_text = results["documents"][0][0]
matched_id = results["ids"][0][0]

print(f"\nResult from Persistent Database:")
print(f"   Module ID:   {matched_id}")
print(f"   Description: {matched_text}")
