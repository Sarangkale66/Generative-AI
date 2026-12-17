# GenAI Learning Projects

Hands-on Python projects for learning Generative AI: LLM APIs, LangChain runnables and tool calling, RAG, LangGraph, and multi-agent research.

## Projects

| Folder | What it covers |
|---|---|
| [`01_GENAI/`](01_GENAI) | Chat and embedding models (Gemini, Groq, Hugging Face local CPU/GPU), a chatbot and a resume checker with UI |
| [`RAG/`](RAG) | Document loaders, text splitters, vector databases, retrievers, and a company handbook AI assistant |
| [`03_RunnableAndToolCalling/`](03_RunnableAndToolCalling) | LangChain runnables (sequential, parallel, lambda, passthrough) and tool calling up to a full agent loop |
| [`04_Langgraph/`](04_Langgraph) | LangGraph basics: conditional edges, loops, reducers, tool calling, checkpointing, human-in-the-loop, streaming |
| [`05_AdvanceDeepResearch/`](05_AdvanceDeepResearch) | A multi-agent deep research pipeline with web search |

## Getting started

```bash
git clone --recurse-submodules <this-repo-url>
cd <repo>/<project-folder>

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt        # where the folder has one

cp .env.example .env                   # then put your own API keys in .env
```

The RAG handbook data (`RAG/public/clef_handbook`) is a git submodule of [clef/handbook](https://github.com/clef/handbook). If you cloned without `--recurse-submodules`, run `git submodule update --init`.

## API keys

Each project reads keys from its own `.env` file. `.env` files are git-ignored; never commit real keys. Free keys:

- Groq: https://console.groq.com
- Google Gemini: https://aistudio.google.com/apikey
- Hugging Face: https://huggingface.co/settings/tokens
- Tavily: https://tavily.com
- Anthropic: https://console.anthropic.com
