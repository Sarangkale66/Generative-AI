from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
# Model Initialize
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs= { "device": "cpu" },
    encode_kwargs= { "normalize_embeddings": True }
)

# Single Query 
vector = embeddings.embed_query("Tom and Jerry")
print("vector len:", len(vector))
print(vector)

# Embed multiple document
vector = embeddings.embed_documents([
    "List of embeddings, one for each text.",
    "The list of texts to embed",
    "texts: The list of texts to embed."
])
print("vector len:", len(vector))
print(vector)
