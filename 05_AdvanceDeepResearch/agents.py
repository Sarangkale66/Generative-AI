import os
import time
from langchain_anthropic import ChatAnthropic
from langchain_groq import ChatGroq
from tools import web_search, scrape_url
from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware, ModelCallLimitMiddleware
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# llm = ChatGroq(
#     model="openai/gpt-oss-120b",
#     temperature=0,
#     max_tokens=4096,
#     max_retries=5,
#     api_key=os.getenv("GROQ_API_KEY")
# )

llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
    max_tokens=4096,
    max_retries=5,
    api_key=os.getenv("ANTHROPIC_API_KEY")
)


def ask_agent(agent, message:str) -> str:
    prompt_msg = message
    for attempt in range(3):
        try:
            result = agent.invoke({ "messages": [( "user", prompt_msg )] })
            return result["messages"][-1].content
        except Exception as e:
            err_str = str(e)
            if "tool_use_failed" in err_str and attempt < 2:
                prompt_msg = (
                    f"{message}\n\n"
                    "IMPORTANT: Use ONLY the declared tool with its exact single argument "
                    "('query' for web_search, or 'url' for scrape_url). "
                    "Do NOT pass 'cursor' or 'id', and do NOT call 'web_open'."
                )
                time.sleep(1)
                continue
            raise


planner_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a research planner. You break a big topic into smaller research questions."),
    ("human", """Topic: {topic}
Break this topic into exactly 4 research questions that together cover it deeply:
1. What is it? (basics / background)
2. What is happening right now? (latest news and developments)
3. What do the numbers say? (statistics, data, facts)
4. What are the pros, cons or future of it? (expert opinions)
Return ONLY the 4 questions, one per line. No numbering, no extra text.
    """),
]) 

SEARCH_SYSTEM_PROMPT = """You are a web research assistant. You ONLY have one tool: `web_search`.
Tool schema: `web_search(query: str)` — takes a single string parameter `query`.

Strict Rules:
1. Call `web_search` ONLY with `{"query": "<your search terms>"}`.
2. NEVER pass parameters like `cursor`, `id`, or `url`.
3. NEVER call `web_open`, `browser`, `open`, or `find` — they do not exist.
4. Call `web_search` EXACTLY ONCE with a well-chosen query, and then immediately write a concise, factual summary (200-300 words).
5. Always include the exact full `https://...` URLs returned by `web_search` (never write placeholders like `【1†URL】`)."""

def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=SEARCH_SYSTEM_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(tool_name="web_search", run_limit=1, exit_behavior="continue"),
            ModelCallLimitMiddleware(run_limit=4, exit_behavior="end")
        ]
    )

READER_SYSTEM_PROMPT = """You are a web content reader assistant. You ONLY have one tool: `scrape_url`.
Tool schema: `scrape_url(url: str)` — takes a single string parameter `url`.

Strict Rules:
1. Call `scrape_url` ONLY with `{"url": "<full https url from search results>"}`.
2. NEVER pass parameters like `cursor` or `id`.
3. NEVER call `web_open`, `browser`, `web_search`, or `open` — they do not exist.
4. Pick the single most relevant URL from the search results, call `scrape_url` EXACTLY ONCE, and summarize the key detailed findings (250-350 words) along with the scraped URL."""

def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=READER_SYSTEM_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(tool_name="scrape_url", run_limit=1, exit_behavior="continue"),
            ModelCallLimitMiddleware(run_limit=4, exit_behavior="end")
        ]
    )

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (answer EACH research question with its own heading)
- Conclusion
- Sources (list all exact https:// URLs found in the research)

Be detailed, factual, concise (around 900-1200 words total so every section completes cleanly), and professional."""),
])


reviewer_prompt = ChatPromptTemplate.from_messages([
     ("system", "You are a sharp and constructive research reviewer. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

planner_chain = planner_prompt | llm | StrOutputParser()

writer_chain = writer_prompt | llm | StrOutputParser()

reviewer_chain = reviewer_prompt | llm | StrOutputParser()