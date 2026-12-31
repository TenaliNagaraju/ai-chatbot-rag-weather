"""Streamlit UI for AI Chatbot with RAG & Live Weather Tool Integration."""

from __future__ import annotations

import streamlit as st

from src.chatbot import ChatResponse, handle_chat_turn
from src.config import SAMPLE_DOC_PATH, AppConfig
from src.llm import check_ollama_status
from src.rag import RAGKnowledgeBase, extract_documents_from_bytes

st.set_page_config(
    page_title="AI Chatbot | RAG & Live Weather",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle polished styling for badges and layout.
st.markdown(
    """
    <style>
    .mode-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 6px;
        margin-right: 6px;
    }
    .badge-rag { background: #1E3A8A; color: #DBEAFE; }
    .badge-weather { background: #065F46; color: #D1FAE5; }
    .badge-general { background: #334155; color: #E2E8F0; }
    .badge-fallback { background: #78350F; color: #FEF3C7; }
    .meta-line { font-size: 0.78rem; color: #94A3B8; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "kb" not in st.session_state:
        st.session_state.kb = RAGKnowledgeBase()
    if "index_summary" not in st.session_state:
        st.session_state.index_summary = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _render_badge(mode: str, metadata: dict | None = None) -> None:
    labels = {
        "rag": ("badge-rag", "📄 RAG Document Q&A"),
        "weather": ("badge-weather", "🌤️ Live Weather Tool"),
        "general": ("badge-general", "💬 General Chat"),
        "fallback": ("badge-fallback", "⚠️ Fallback Handler"),
    }
    cls, text = labels.get(mode, ("badge-general", "💬 Chat"))
    extra = ""
    if metadata and metadata.get("used_fallback"):
        extra = '<span class="mode-badge badge-fallback">heuristic fallback</span>'
    st.markdown(
        f'<span class="mode-badge {cls}">{text}</span>{extra}',
        unsafe_allow_html=True,
    )


def _render_response_details(
    routing_reason: str,
    sources: list,
    metadata: dict,
) -> None:
    if not sources and not routing_reason:
        return
    with st.expander("🔍 Routing & Source Details", expanded=False):
        if routing_reason:
            st.markdown(f"**Routing reason:** {routing_reason}")
        if metadata:
            latency = metadata.get("latency_ms", "—")
            provider = metadata.get("provider", "—")
            model = metadata.get("model", "—")
            st.markdown(
                f"**Runtime:** `{provider}` / `{model}` · **Latency:** `{latency} ms`"
            )
        if sources:
            st.markdown("**Cited Sources:**")
            for src in sources:
                st.markdown(
                    f"- **[{src.get('tag', 'Source')}]** `{src.get('source', '')}` "
                    f"(p.{src.get('page', '-')}, score `{src.get('score', '-')}`)\n"
                    f"  > {src.get('excerpt', '')}"
                )


def _render_weather_metrics(weather_data: dict | None) -> None:
    if not weather_data:
        return
    cols = st.columns(4)
    cols[0].metric("Temperature", f"{weather_data['temperature_c']:.1f}°C")
    cols[1].metric("Feels Like", f"{weather_data['feels_like_c']:.1f}°C")
    cols[2].metric("Humidity", f"{weather_data['humidity_pct']}%")
    cols[3].metric("Wind", f"{weather_data['wind_speed_kmh']:.1f} km/h")


_init_session_state()

# ========================== SIDEBAR ==========================
with st.sidebar:
    st.title("⚙️ Controls")

    st.subheader("1. LLM Provider")
    default_env = AppConfig.from_env()
    provider_options = ["ollama", "openai_compatible"]
    provider_choice = st.radio(
        "Select backend",
        options=provider_options,
        index=provider_options.index(default_env.llm_provider),
        format_func=lambda p: (
            "Local Ollama (localhost)" if p == "ollama" else "Cloud OpenAI-Compatible"
        ),
        help="Use Local Ollama in VS Code. Use Cloud OpenAI-Compatible (e.g. Groq) when deployed live.",
    )

    if provider_choice == "ollama":
        base_url = st.text_input("Ollama Base URL", value=default_env.ollama_base_url)
        online, available_models, status_msg = check_ollama_status(base_url)
        if online:
            st.success(f"Ollama online · {len(available_models)} model(s)")
        else:
            st.warning(
                "Ollama not detected. Run `ollama serve` or open the Ollama app. "
                "Weather lookups still work via fallback."
            )

        if available_models:
            default_idx = (
                available_models.index(default_env.ollama_chat_model)
                if default_env.ollama_chat_model in available_models
                else 0
            )
            model_name = st.selectbox(
                "Chat Model",
                options=available_models,
                index=default_idx,
            )
        else:
            model_name = st.text_input("Chat Model", value=default_env.ollama_chat_model)
        api_key = ""
    else:
        base_url = st.text_input(
            "OpenAI-Compatible Base URL",
            value=default_env.openai_base_url,
            help="Groq: https://api.groq.com/openai/v1 | OpenRouter: https://openrouter.ai/api/v1",
        )
        model_name = st.text_input("Model Name", value=default_env.openai_model)
        api_key = st.text_input(
            "API Key",
            value=default_env.openai_api_key,
            type="password",
            help="Set OPENAI_API_KEY in Streamlit Secrets for live deployment.",
        )

    config = AppConfig.from_env(
        provider_override=provider_choice,
        model_override=model_name,
        base_url_override=base_url,
        api_key_override=api_key,
    )

    st.divider()
    st.subheader("2. Routing Mode")
    forced_mode = st.selectbox(
        "Workflow selection",
        options=["auto", "rag", "weather", "general"],
        format_func=lambda m: {
            "auto": "Auto (LangChain Structured Router)",
            "rag": "RAG Document Q&A only",
            "weather": "Live Weather Tool only",
            "general": "General Chat only",
        }[m],
    )

    st.divider()
    st.subheader("3. Knowledge Base (RAG)")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns(2)
    index_clicked = col_a.button("Index Files", use_container_width=True, type="primary")
    sample_clicked = col_b.button("Load Sample", use_container_width=True)

    if index_clicked and uploaded_files:
        with st.spinner("Indexing documents..."):
            try:
                all_docs = []
                for f in uploaded_files:
                    all_docs.extend(extract_documents_from_bytes(f.name, f.getvalue()))
                summary = st.session_state.kb.build_index(all_docs, config)
                st.session_state.index_summary = summary
                st.success(
                    f"Indexed {summary.document_count} file(s) → {summary.chunk_count} chunks"
                )
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if sample_clicked:
        with st.spinner("Loading sample handbook..."):
            try:
                sample_bytes = SAMPLE_DOC_PATH.read_bytes()
                docs = extract_documents_from_bytes(SAMPLE_DOC_PATH.name, sample_bytes)
                summary = st.session_state.kb.build_index(docs, config)
                st.session_state.index_summary = summary
                st.success(
                    f"Loaded {SAMPLE_DOC_PATH.name} ({summary.chunk_count} chunks)"
                )
            except Exception as exc:
                st.error(f"Sample load failed: {exc}")

    if st.session_state.index_summary:
        s = st.session_state.index_summary
        backend_label = (
            "FAISS + Ollama Embeddings"
            if s.backend == "faiss_ollama"
            else "TF-IDF Retrieval Fallback"
        )
        st.caption(
            f"**Active KB:** {', '.join(s.filenames)}  \n"
            f"**Chunks:** {s.chunk_count} · **Index:** {backend_label}"
        )
        if st.button("Clear Knowledge Base", use_container_width=True):
            st.session_state.kb.clear()
            st.session_state.index_summary = None
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ========================== MAIN PANEL ==========================
st.title("🤖 AI Chatbot — RAG & Live Weather")
st.caption(
    "Unified LangChain assistant with **structured prompt routing**, "
    "**context-grounded RAG document Q&A**, **real-time Open-Meteo weather lookup**, "
    "and dependable fallback handling."
)

# Starter prompt chips when chat is empty
if not st.session_state.messages:
    st.markdown("**Try one of these prompts:**")
    c1, c2, c3 = st.columns(3)
    if c1.button("🌤️ Weather in Bengaluru", use_container_width=True):
        st.session_state.pending_prompt = "What is the current weather in Bengaluru?"
    if c2.button("📄 Leave Policy (RAG)", use_container_width=True):
        st.session_state.pending_prompt = (
            "According to the sample handbook, how many annual leave days do employees get?"
        )
    if c3.button("💬 What can you do?", use_container_width=True):
        st.session_state.pending_prompt = (
            "Briefly explain how your RAG and live weather workflows work."
        )

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_badge(msg.get("mode", "general"), msg.get("metadata"))
            _render_weather_metrics(msg.get("weather_data"))
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_response_details(
                msg.get("routing_reason", ""),
                msg.get("sources", []),
                msg.get("metadata", {}),
            )

# Handle input (typed or from starter button)
user_prompt = st.chat_input("Ask about your documents, live weather, or anything else...")
if not user_prompt and st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing & generating response..."):
            result: ChatResponse = handle_chat_turn(
                query=user_prompt,
                history=st.session_state.messages[:-1],
                kb=st.session_state.kb,
                config=config,
                forced_mode=forced_mode,
            )

        _render_badge(result.mode, result.metadata)
        _render_weather_metrics(result.weather_data)
        st.markdown(result.answer)
        _render_response_details(
            result.routing_reason,
            result.sources,
            result.metadata,
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "mode": result.mode,
            "routing_reason": result.routing_reason,
            "sources": result.sources,
            "weather_data": result.weather_data,
            "metadata": result.metadata,
        }
    )
