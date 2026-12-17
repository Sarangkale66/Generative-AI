from langchain_community.document_loaders import CSVLoader

# 1. Point to the CSV file
loader = CSVLoader("public/salary_bands.csv")

# 2. Each row becomes one Document
rows = loader.load()

# 3. Print row count & first row
print(f"Total Rows Loaded: {len(rows)}")
print("\n--- Row 1 ---")
print(rows[0].page_content)
