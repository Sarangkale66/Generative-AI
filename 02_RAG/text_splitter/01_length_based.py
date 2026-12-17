# ==============================================================
# 1. Length-Based Text Splitter (CharacterTextSplitter)
# ==============================================================
# Concept:
# Splits text blindly based on character count and a single separator.
# It does NOT understand grammar, paragraphs, or sentence structures.
# ==============================================================

from langchain_text_splitters import CharacterTextSplitter

text = """Artificial intelligence is transforming industries across the globe.
Machine learning models learn patterns directly from vast amounts of data.
Deep learning uses artificial neural networks inspired by the human brain.
Natural language processing allows computers to understand human language."""

# Initialize splitter
splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

print(f"Total Chunks: {len(chunks)}\n")
for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i + 1} (Length: {len(chunk)}) ---")
    print(chunk)
    print()
