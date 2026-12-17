# ==============================================================
# 4. Semantic Meaning-Based Text Splitter (SemanticChunker - Experimental)
# ==============================================================
# Concept:
# Instead of character counts or headers, it calculates embedding
# vectors for each sentence using a semantic embedding model.
# When the cosine distance between sentences spikes, it splits!
#
# Model used:
# 'sentence-transformers/all-MiniLM-L6-v2' (Industry benchmark for embeddings)
# ==============================================================

import warnings
warnings.filterwarnings("ignore")

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
# pyrefly: ignore [missing-import]
from langchain_experimental.text_splitter import SemanticChunker

# 1. Realistic text with 2 distinct topics:
# Topic 1: HR & Employee Benefits
# Topic 2: Machine Learning & GPU Training
text = """
Employees are eligible for 20 days of paid vacation per year.
Comprehensive medical and dental insurance begins on day one of employment.
The machine learning training pipeline runs on Nvidia H100 GPUs.
Gradient descent updates the model weights to minimize the loss function.
"""

# 2. Initialize the gold-standard open-source embedding model:
# 'sentence-transformers/all-MiniLM-L6-v2' (Fast, 384-dimensional vector space)
embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 3. Initialize SemanticChunker:
# We use 'percentile' at 50% to split exactly at the median similarity drop
semantic_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=50
)

# 4. Split the text
chunks = semantic_splitter.split_text(text)

# 5. Display the output
print("=== SEMANTIC CHUNKER OUTPUT (Using all-MiniLM-L6-v2) ===")
print(f"Total Chunks Created: {len([c for c in chunks if c.strip()])}\n")

chunk_num = 1
for chunk in chunks:
    clean_chunk = chunk.strip()
    if clean_chunk:
        print(f"--- Chunk {chunk_num} (Length: {len(clean_chunk)} chars) ---")
        print(clean_chunk)
        print()
        chunk_num += 1

print("==================================================================")
print("TEACHING TAKEAWAYS FOR STUDENTS:")
print("1. It uses 'sentence-transformers/all-MiniLM-L6-v2' to detect meaning shifts.")
print("2. Notice how it separated HR Benefits from Machine Learning GPUs!")
print("3. Why it is still experimental:")
print("   - High latency: Every sentence requires an embedding calculation.")
print("   - Threshold sensitivity: 0.5 works here, but may fail on other docs.")
print("   - No min/max chunk size control (unlike chunk_size=500).")
print("==================================================================")
