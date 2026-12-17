import os
os.environ["USER_AGENT"] = "MyRAGBot/1.0"

from langchain_community.document_loaders import WebBaseLoader

# 1. Point to any website URL
loader = WebBaseLoader("https://example.com")

# 2. Scrape and extract text
docs = loader.load()

# 3. Print extracted content & metadata
print("--- Web Content ---")
print(docs[0].page_content.strip())

print("\n--- Source Metadata ---")
print(docs[0].metadata)
