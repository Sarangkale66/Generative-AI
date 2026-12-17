from dotenv import load_dotenv
load_dotenv()

import torch
from langchain_huggingface import HuggingFaceEmbeddings

print("Using GPU:", torch.cuda.get_device_name(0))

# Model Initialize
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs= { "device": "cuda" },
    encode_kwargs= { "normalize_embeddings": True }
)

# Single Query 
vector = embeddings.embed_query("Tom and Jerry")
print("vector len:", len(vector))
print(vector[:5])

# Embed multiple document
vector = embeddings.embed_documents([
    "List of embeddings, one for each text.",
    "The list of texts to embed",
    "texts: The list of texts to embed."
])
print("vector 1 len:", len(vector[0]))
print("vector 2 len:", len(vector[1]))
print("vector 3 len:", len(vector[2]))
print(vector[0][:5])
