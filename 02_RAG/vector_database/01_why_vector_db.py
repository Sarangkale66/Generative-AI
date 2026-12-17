import chromadb

documents = [
    "A golden retriever is barking cheerfully in the garden.",  # About dogs
    "The recipe requires two cups of flour and three eggs.",     # About cooking
    "Electric cars use rechargeable lithium-ion battery packs.", # About vehicles
    "Python is a popular programming language for AI.",        # About coding
]

query = "which language we are going to use in AI"
print(f"\nUser Query: '{query}'\n")

# Step 1: Create an in-memory ChromaDB client
client = chromadb.Client()

# Step 2: Create a collection (like a table in SQL)
collection = client.create_collection(name="demo_collection")

# Step 3: Add documents with unique IDs (Chroma automatically calculates embeddings!)
collection.add(
    documents=documents,
    ids=["doc1", "doc2", "doc3", "doc4"]
)

# Step 4: Search for the closest match by meaning
results = collection.query(
    query_texts=[query],
    n_results=3  # We want the single best match
)

best_match = results["documents"][0]
best_id = results["ids"][0][0]
distance = results["distances"][0][0]

print(f" Result: Found match! [ID's: {best_id}]")
print(f" Matched Text: '{best_match}'")
print(f" Distance Score: {distance:.4f} (Lower means more similar)")
