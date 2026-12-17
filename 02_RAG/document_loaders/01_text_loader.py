from langchain_community.document_loaders import TextLoader

# 1. Point to the file
loader = TextLoader("public/leave_policy.txt", encoding="utf-8")

# 2. Load the document
docs = loader.load()

# 3. See what was extracted
print("--- Document Content ---")
print(docs[0].page_content)

print("\n--- Document Metadata ---")
print(docs[0].metadata)
