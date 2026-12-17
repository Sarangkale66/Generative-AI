# ==============================================================
# 3. Document Structure-Based Splitter
#    Part A: MarkdownHeaderTextSplitter (Markdown Structure)
#    Part B: PythonCodeTextSplitter     (Python Code Structure)
#    Part C: Language.JS Splitter       (JavaScript Code Structure)
# ==============================================================
# Concept:
# Understands real syntax rules:
# - Markdown  : Splits by headers (#, ##, ###) and preserves metadata.
# - Python    : Splits by (class, def) to keep Python functions intact.
# - JavaScript: Splits by (function, class, const, let) for JS files.
# ==============================================================

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    PythonCodeTextSplitter,
    RecursiveCharacterTextSplitter,
    Language
)

# --------------------------------------------------------------
# Part A: Markdown Document Splitter
# --------------------------------------------------------------
print("=== PART A: MARKDOWN HEADER TEXT SPLITTER ===")

markdown_document = """
# Company Policies

Welcome to CompanyMate. Here are the core employee guidelines.

## Remote Work Policy
Employees can work remotely up to 2 days a week with manager approval.
Core collaboration hours are 10:00 AM to 4:00 PM EST.

## Leave Policy
Full-time employees receive 20 days of paid annual leave.
Sick leaves require doctor certification after 2 consecutive days.
"""

# Define which markdown headers to split on
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)

markdown_docs = markdown_splitter.split_text(markdown_document)

print(f"Total Sections Created: {len(markdown_docs)}\n")
for i, doc in enumerate(markdown_docs):
    print(f"--- Section {i + 1} ---")
    print(f"Metadata : {doc.metadata}")
    print(f"Content  : {doc.page_content.strip()}")
    print()


# --------------------------------------------------------------
# Part B: Python Code Text Splitter
# --------------------------------------------------------------
print("=== PART B: PYTHON CODE TEXT SPLITTER ===")

python_code = """
def add_numbers(a, b):
    # Function to calculate sum
    result = a + b
    return result

class Calculator:
    def __init__(self, brand):
        self.brand = brand

    def multiply(self, x, y):
        return x * y
"""

python_splitter = PythonCodeTextSplitter(
    chunk_size=100,
    chunk_overlap=0
)

py_chunks = python_splitter.split_text(python_code)

print(f"Total Python Chunks Created: {len(py_chunks)}\n")
for i, chunk in enumerate(py_chunks):
    print(f"--- Python Chunk {i + 1} ---")
    print(chunk.strip())
    print()


# --------------------------------------------------------------
# Part C: JavaScript Code Text Splitter
# --------------------------------------------------------------
print("=== PART C: JAVASCRIPT CODE TEXT SPLITTER ===")

javascript_code = """
function calculateTotal(price, tax) {
    // Calculate total price with tax
    const total = price + (price * tax);
    return total;
}

class UserService {
    constructor(apiUrl) {
        this.apiUrl = apiUrl;
    }

    async getUser(id) {
        return fetch(`${this.apiUrl}/users/${id}`);
    }
}
"""

# Splits by JavaScript constructs (function, class, async, etc.)
js_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.JS,
    chunk_size=120,
    chunk_overlap=0
)

js_chunks = js_splitter.split_text(javascript_code)

print(f"Total JavaScript Chunks Created: {len(js_chunks)}\n")
for i, chunk in enumerate(js_chunks):
    print(f"--- JS Chunk {i + 1} ---")
    print(chunk.strip())
    print()
