# ==============================================================
# 2. Text Structure-Based Splitter (RecursiveCharacterTextSplitter)
# ==============================================================
# Concept:
# The INDUSTRY STANDARD for RAG applications.
# Instead of 1 separator, it tries a list of separators in order:
# ["\n\n", "\n", " ", ""]
# This keeps paragraphs together first, then sentences, then words!
# ==============================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """Employees are permitted to work remotely up to two days per week with manager approval. Core working hours are 10:00 AM to 5:00 PM local time.

All leave requests exceeding 3 consecutive days must be submitted at least two weeks in advance through the HR portal.

Reimbursements for home office equipment (monitors, chairs) can be claimed up to $1,000 within your first 90 days."""

# Initialize recursive splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

print(f"Total Chunks: {len(chunks)}\n")
for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i + 1} (Length: {len(chunk)}) ---")
    print(chunk)
    print()
