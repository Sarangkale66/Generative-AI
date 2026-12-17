# ==============================================================
# Lesson 2: ChromaDB Fundamentals (The 4 Core Steps)
# ==============================================================
# Every single interaction with ChromaDB follows the same 4 steps:
# Step 1: Initialize Client
# Step 2: Create a Collection (A bucket/table for your data)
# Step 3: Add Data (Text chunks + Unique IDs)
# Step 4: Query Data (Ask questions, get top matches)
# ==============================================================

import chromadb

print("=" * 60)
print("ChromaDB Step-by-Step Fundamentals")
print("=" * 60)

# --------------------------------------------------------------
# STEP 1: Initialize the ChromaDB Client
# --------------------------------------------------------------
# chromadb.Client() creates an in-memory database (temporary in RAM).
client = chromadb.Client()
print("Step 1 Complete: In-memory Chroma client created.")

# --------------------------------------------------------------
# STEP 2: Create a Collection
# --------------------------------------------------------------
# Think of a Collection like a "Table" in SQL or a "Folder" on your computer.
# It holds a group of related chunks.
collection = client.create_collection(name="animal_facts")
print("Step 2 Complete: Collection 'animal_facts' created.")

# --------------------------------------------------------------
# STEP 3: Add Documents to the Collection
# --------------------------------------------------------------
# In Chroma, every document must have:
# 1. 'documents': A list of text strings (your chunks)
# 2. 'ids': A unique string ID for each text (e.g. '1', '2', 'chunk_1')
facts = [
    "Cheetahs are the fastest land mammals, reaching speeds up to 70 mph.",
    "Blue whales are the largest creatures known to have ever lived on Earth.",
    "Chameleons can move their eyes independently to look in two directions at once.",
    "Peregrine falcons are the fastest birds, diving at over 200 mph.",
    "Honey bees communicate the location of flowers through a waggle dance."
]

ids = ["animal_1", "animal_2", "animal_3", "animal_4", "animal_5"]

# When you call .add(), Chroma automatically converts each sentence
# into a vector embedding under the hood!
collection.add(
    documents=facts,
    ids=ids
)
print(f"Step 3 Complete: Added {len(facts)} documents into collection.")

# --------------------------------------------------------------
# STEP 4: Query the Collection (Top-K Search)
# --------------------------------------------------------------
# We ask a question and ask for 'n_results=2' (Top 2 most relevant chunks)
user_question = "Which creature is the fastest runner on ground?"
print(f"\nUser Question: '{user_question}'")
print("Searching for Top 2 closest matches...\n")

results = collection.query(
    query_texts=[user_question],
    n_results=2
)

# --------------------------------------------------------------
# Understanding the Output Structure
# --------------------------------------------------------------
# results is a dictionary containing:
# - 'ids': list of matched IDs
# - 'documents': list of matched text strings
# - 'distances': list of distance numbers (smaller = closer)
print("--- Search Results ---")
for rank in range(len(results["documents"][0])):
    matched_id = results["ids"][0][rank]
    matched_text = results["documents"][0][rank]
    distance = results["distances"][0][rank]
    
    print(f"Rank {rank + 1}:")
    print(f"   ID:       {matched_id}")
    print(f"   Text:     {matched_text}")
    print(f"   Distance: {distance:.4f}")
    print("-" * 50)