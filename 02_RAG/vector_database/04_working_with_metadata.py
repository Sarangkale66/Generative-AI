# ==============================================================
# Lesson 4: Metadata and Metadata Filtering
# ==============================================================
# What is Metadata?
# Metadata is "data about data" (extra tags/labels attached to a chunk).
#
# Examples of Metadata:
# - source: "employee_handbook.pdf"
# - department: "HR"
# - year: 2024
# - page_number: 12
#
# Why is Metadata so important?
# HYBRID FILTERING: You can search by semantic meaning AND simultaneously
# filter by exact rules (e.g. search meaning of 'leave policy' ONLY in 'HR' docs).
# ==============================================================

import chromadb

print("=" * 60)
print("ChromaDB: Metadata and Filtered Search (Hybrid Filtering)")
print("=" * 60)

client = chromadb.Client()
collection = client.create_collection(name="company_knowledge_base")

# 1. Documents with attached metadata dictionaries:
policies = [
    # HR Policies
    "Employees receive 20 days of paid vacation annually, plus 10 sick leaves.",
    "Health insurance covers employee, spouse, and up to two dependent children.",
    # IT / Engineering Policies
    "Production database passwords must be rotated every 90 days with 16 characters.",
    "All developer workstations must have disk encryption and VPN enabled.",
    # Finance Policies
    "Travel meal expenses can be reimbursed up to $75 per day with valid receipts.",
    "Company credit cards must only be used for pre-approved business purchases."
]

ids = ["hr_1", "hr_2", "it_1", "it_2", "fin_1", "fin_2"]

# Metadata list must match the length of documents exactly!
metadatas = [
    {"department": "HR", "category": "benefits", "year": 2024},
    {"department": "HR", "category": "insurance", "year": 2024},
    {"department": "IT", "category": "security", "year": 2024},
    {"department": "IT", "category": "hardware", "year": 2024},
    {"department": "Finance", "category": "travel", "year": 2024},
    {"department": "Finance", "category": "expenses", "year": 2024},
]

collection.add(
    documents=policies,
    metadatas=metadatas,
    ids=ids
)
print(f"Added {len(policies)} documents with rich metadata tags.")

# --------------------------------------------------------------
# SCENARIO A: Normal Semantic Search (No Filter)
# --------------------------------------------------------------
query = "What are the rules regarding password security?"
print(f"\n--- [Scenario A] Unfiltered Query: '{query}' ---")

results = collection.query(
    query_texts=[query],
    n_results=1
)
print(f"Top Match: {results['documents'][0][0]}")
print(f"Metadata:  {results['metadatas'][0][0]}")

# --------------------------------------------------------------
# SCENARIO B: Semantic Search WITH Metadata Filter (where=...)
# --------------------------------------------------------------
# Suppose a user asks: "How do I claim my expenses?"
# But we ONLY want answers from the "Finance" department!
finance_query = "How do I get refunded for food during business trips?"
print(f"\n--- [Scenario B] Query with Filter: '{finance_query}' ---")
print("Filter applied: where={'department': 'Finance'}")

filtered_results = collection.query(
    query_texts=[finance_query],
    n_results=1,
    where={"department": "Finance"}  # <--- METADATA FILTER!
)

print(f"Top Match: {filtered_results['documents'][0][0]}")
print(f"Metadata:  {filtered_results['metadatas'][0][0]}")

# --------------------------------------------------------------
# SCENARIO C: Advanced Filter ($and / $eq)
# --------------------------------------------------------------
# You can also combine filters:
print("\n--- [Scenario C] Multi-condition Filter ---")
print("Filter applied: department == 'HR' AND category == 'benefits'")

multi_filter_results = collection.query(
    query_texts=["time off from work"],
    n_results=1,
    where={
        "$and": [
            {"department": {"$eq": "HR"}},
            {"category": {"$eq": "benefits"}}
        ]
    }
)
print(f"Top Match: {multi_filter_results['documents'][0][0]}")
print(f"Metadata:  {multi_filter_results['metadatas'][0][0]}")

print("\n💡 TEACHING NOTE:")
print("Explain to students that metadata turns a VectorDB into a super-powered database:")
print("It combines the intelligence of AI with the precision of SQL filters!")
print("=" * 60)
