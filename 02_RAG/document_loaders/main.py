from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    WebBaseLoader
)

# 1. Text Loader
text_docs = TextLoader("public/leave_policy.txt", encoding="utf-8").load()

# 2. PDF Loader
pdf_docs = PyPDFLoader("public/company_handbook.pdf").load()

# 3. CSV Loader
csv_docs = CSVLoader("public/salary_bands.csv").load()

# 4. Web Loader
web_docs = WebBaseLoader("https://example.com").load()

# Combine all documents
all_docs = text_docs + pdf_docs + csv_docs + web_docs

print("--- SUMMARY OF LOADED DOCUMENTS ---")
print(f"Text Docs : {len(text_docs)}")
print(f"PDF Pages : {len(pdf_docs)}")
print(f"CSV Rows  : {len(csv_docs)}")
print(f"Web Docs  : {len(web_docs)}")
print(f"TOTAL DOCS: {len(all_docs)}")
