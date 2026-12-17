from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

vector = embeddings.embed_query("my name is Raj")
print("vector length:" ,len(vector))
print(vector[:5])

vector = embeddings.embed_documents([
    "List of embeddings, one for each text.",
    "The list of texts to embed",
    "texts: The list of texts to embed."
])
print("vector 1 len:", len(vector[0]))
print("vector 2 len:", len(vector[1]))
print("vector 3 len:", len(vector[2]))
print(vector[0][:5])