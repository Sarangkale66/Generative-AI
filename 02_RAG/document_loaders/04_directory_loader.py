from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader

# 1. Load all .txt files from the public folder
txt_loader = DirectoryLoader("public", glob="*.txt", loader_cls=TextLoader)
txt_docs = txt_loader.load()

# 2. Load all .pdf files from the public folder
pdf_loader = DirectoryLoader("public", glob="*.pdf", loader_cls=PyPDFLoader)
pdf_docs = pdf_loader.load()

# 3. Combine everything
all_docs = txt_docs + pdf_docs

print(f"Loaded {len(txt_docs)} Text document(s)")
print(f"Loaded {len(pdf_docs)} PDF page(s)")
print(f"Total documents ready for RAG: {len(all_docs)}")
