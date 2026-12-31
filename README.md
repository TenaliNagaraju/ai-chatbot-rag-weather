# AI Chatbot with RAG & Live Weather Tool Integration

An end-to-end **Applied AI Chatbot** built with **Python, Streamlit, LangChain, RAG, LLMs, and Prompt Engineering**.  
It unifies two real-world workflows inside a single multi-turn chat interface:

1. **📄 RAG Document Q&A** — Upload PDF, TXT, or Markdown files and ask strictly context-grounded questions with inline source citations.
2. **🌤️ Live Weather Tool** — Real-time weather and 3-day forecast lookup powered by [Open-Meteo](https://open-meteo.com/) (free, no API key required).

---

## Architecture

```mermaid
flowchart LR
    U[User Message] --> R["LangChain Structured Router\n(JSON Schema + Heuristic Fallback)"]
    R -->|weather| W["Open-Meteo Weather Tool\n(Geocoding + Live Forecast)"]
    R -->|rag| K["RAG Pipeline\n(FAISS + Ollama / TF-IDF Fallback)"]
    R -->|general| G[General Chat Prompt]
    W --> F["Standardized Response Envelope\n(Mode Badge + Sources + Latency)"]
    K --> F
    G --> F
    F --> UI[Streamlit Multi-Turn Chat UI]
```

## Key Engineering Highlights
- **Local-First LLM Integration (`Ollama`)**: Runs privately and free on `http://localhost:11434` via `langchain-ollama` (`llama3.2` + `nomic-embed-text`).
- **Cloud-Deploy Ready**: Switch to any OpenAI-compatible API (e.g., **Groq**, **OpenRouter**, **OpenAI**) via `.env` or **Streamlit Secrets** for a public live resume link.
- **Structured Prompt Routing**: LangChain prompt classifies intent into `rag`, `weather`, or `general` and extracts city entities, with a deterministic heuristic fallback if a smaller model returns invalid JSON.
- **Strict Grounding & Citations**: RAG answers are constrained to retrieved chunks with `[Source N]` tags and explicit refusal when information is absent.
- **Graceful Degradation**:
  - If Ollama embeddings aren't available (or in cloud mode), retrieval falls back seamlessly from **FAISS + OllamaEmbeddings** to lightweight **TF-IDF cosine similarity**.
  - If the LLM is offline during a weather lookup, the chatbot still renders standardized live weather Markdown directly from Open-Meteo.

---

## Project Structure

```text
AI_Chatbot/
├── app.py                   # Streamlit chat interface & sidebar controls
├── src/
│   ├── config.py            # .env & Streamlit Secrets config loader
│   ├── llm.py               # Ollama local & OpenAI-compatible LLM factory
│   ├── prompts.py           # Structured router, RAG, weather & general prompts
│   ├── rag.py               # PDF/TXT/MD ingestion, FAISS/Ollama & TF-IDF fallback
│   ├── router.py            # LangChain intent router + heuristic fallback
│   ├── weather.py           # Open-Meteo real-time weather client
│   └── chatbot.py           # Orchestrator & standardized response envelope
├── data/
│   └── sample_handbook.txt  # Built-in sample doc to test RAG instantly
├── tests/
│   └── test_core.py         # Unit tests
├── .streamlit/config.toml   # Streamlit theme & upload settings
├── .env.example             # Sample environment configuration
└── requirements.txt
```

---

## Run Locally in VS Code (with Ollama)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows (PowerShell)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment file
copy .env.example .env

# 4. Start Ollama and pull models (in another terminal or after opening Ollama app)
ollama pull llama3.2
ollama pull nomic-embed-text

# 5. Launch the app
streamlit run app.py
```

## Run Unit Tests

```bash
pytest -v
```

## Deploy Live (Streamlit Community Cloud)
> **Note:** Local `http://localhost:11434` (Ollama) is only reachable on your machine. For a public live link on your resume, configure a free **OpenAI-compatible cloud API** (such as Groq) in Streamlit Community Cloud **App Settings → Secrets**:

```toml
LLM_PROVIDER = "openai_compatible"
OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
OPENAI_API_KEY = "your_groq_api_key"
OPENAI_MODEL = "llama-3.1-8b-instant"
```

---

## License
MIT
