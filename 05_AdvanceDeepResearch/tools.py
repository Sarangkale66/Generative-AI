import os
import requests
from langchain.tools import tool 
from bs4 import BeautifulSoup
from tavily import TavilyClient
from dotenv import load_dotenv
from pydantic import BaseModel, Field
load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

class WebSearchInput(BaseModel):
    query: str = Field(description="the search query string to loop up on the web")

class ScrapeUrlInput(BaseModel):
    url: str = Field(description="the full http/https URL of the webpage to scrape")

@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on topic. Pass 'query' as a string. it Returns Titles, URLs, snippets"""
    results = tavily.search(query=query, max_results=5)
    out = []
    for r in results['results']:
        out.append(
            f"Title: {r['title']}\nURl: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )
    return "\n-----\n".join(out)

@tool(args_schema=ScrapeUrlInput)
def scrape_url(url: str) -> str: 
    """Scrape and returns clean text content from a given URL for deeper reading. Pass only 'url' as a string."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not Scrape URL: {str(e)}"