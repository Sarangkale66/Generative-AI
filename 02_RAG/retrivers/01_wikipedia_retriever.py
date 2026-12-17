import warnings
warnings.filterwarnings("ignore")

import wikipedia
# 1. Wikipedia requires a User-Agent to comply with Wikimedia API policy
wikipedia.set_user_agent("CompanyMateBot/1.0 (contact@example.com)")
# 2. Enable rate limiting to prevent Wikipedia from blocking rapid requests
wikipedia.set_rate_limiting(True)

from langchain_community.retrievers import WikipediaRetriever

# pyrefly: ignore [missing-argument]
retriever = WikipediaRetriever(
    top_k_results=2,
    doc_content_chars_max=1200,
    lang="en"
)

query = "Christopher Nolan filmography and awards"
docs = retriever.invoke(query)

for i, docs in enumerate(docs, 1):
    print("-----------------")
    print("-----------------")
    print(docs.metadata)
    print(docs.page_content)
    print("-----------------")
    print("-----------------")
