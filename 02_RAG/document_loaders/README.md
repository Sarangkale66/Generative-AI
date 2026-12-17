# Phase 1: Document Loaders (Beginner Friendly)

Document Loaders take external files (PDF, TXT, CSV, Web pages) and turn them into LangChain **Document** objects (`page_content` + `metadata`).

---

## 1. Text Loader (`01_text_loader.py`)
```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("public/leave_policy.txt", encoding="utf-8")
docs = loader.load()

print(docs[0].page_content)
print(docs[0].metadata)
```

---

## 2. PDF Loader (`02_pdf_loader.py`)
```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("public/company_handbook.pdf")
pages = loader.load()

print(f"Total Pages: {len(pages)}")
print(pages[0].page_content)
```

---

## 3. CSV Loader (`03_csv_loader.py`)
```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader("public/salary_bands.csv")
rows = loader.load()

print(f"Total Rows: {len(rows)}")
print(rows[0].page_content)
```

---

## 4. Directory Loader (`04_directory_loader.py`)
```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader

# Load all text files
txt_docs = DirectoryLoader("public", glob="*.txt", loader_cls=TextLoader).load()

# Load all PDF files
pdf_docs = DirectoryLoader("public", glob="*.pdf", loader_cls=PyPDFLoader).load()

all_docs = txt_docs + pdf_docs
print(f"Total documents: {len(all_docs)}")
```

---

## 5. Web Loader (`05_web_loader.py`)
```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://example.com")
docs = loader.load()

print(docs[0].page_content)
```
