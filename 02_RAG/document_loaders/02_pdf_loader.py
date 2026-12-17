from langchain_community.document_loaders import PyPDFLoader

# 1. Point to the PDF
loader = PyPDFLoader("public/company_handbook.pdf")

# 2. Load pages (each page is a Document)
pages = loader.load()

# 3. Print page count & first page
print(f"Total Pages: {len(pages)}")
print("\n--- Page 1 Content ---")
print(pages[0].page_content)

print("\n--- Page 1 Metadata ---")
print(pages[0].metadata)
