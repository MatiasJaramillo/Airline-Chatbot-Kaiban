"""Maharaja-style airline assistant — a demo chatbot (not affiliated with Air India).

This file is the Streamlit UI; the assistant itself lives in agent.py.
Run locally:  streamlit run app.py
"""

import os

import streamlit as st
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from agent import FLIGHT_DATA_LABEL, REQUEST_TIMEOUT_S, Agent, Trace
from flights import FlightProvider, MockAmadeusProvider
from rag import PolicyIndex

MAX_INPUT_CHARS = 1000  # longer messages are cut off by the chat box


# ---------------------------------------------------------------------------
# OpenAI client + RAG index (created once per server process, not per rerun)
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Env var first (local dev), then Streamlit secrets (Streamlit Cloud)."""
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


@st.cache_resource
def get_client() -> OpenAI:
    # Fail fast instead of leaving the user staring at a spinner; the SDK retries
    # connection errors, 429s and 5xx with backoff.
    return OpenAI(api_key=get_api_key(), timeout=REQUEST_TIMEOUT_S, max_retries=2)


@st.cache_resource(show_spinner="Loading Air India policies...")
def get_index() -> PolicyIndex:
    return PolicyIndex(get_client())


@st.cache_resource
def get_flight_provider() -> FlightProvider:
    # Swap point: a real API client with the same search() method goes here.
    return MockAmadeusProvider()


@st.cache_resource
def get_agent() -> Agent:
    return Agent(get_client(), get_index(), get_flight_provider())


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
BOT_AVATAR = "✈️"
WELCOME = """\
Namaste! 🙏 I'm **Maharaja**, a demo travel assistant.

I can answer questions about Air India **baggage, check-in, refunds, pets, infants,
medical assistance and travel documents**, and search **sample flights**.
You can ask in English or हिंदी.
"""
EXAMPLES = [
    "How much cabin baggage can I bring in economy?",
    "Flights from Delhi to Mumbai tomorrow",
    "Can I fly with my cat to London?",
    "क्या मैं पावर बैंक चेक-इन बैग में रख सकता हूँ?",
]


def error_message(e: Exception) -> str:
    if isinstance(e, RateLimitError):
        return "The assistant is getting too many requests right now. Please try again in a minute."
    if isinstance(e, (APITimeoutError, APIConnectionError)):
        return "The AI service took too long to respond. Please try again."
    return "Sorry, something went wrong on my side. Please try again in a moment."


@st.cache_resource
def page_titles() -> dict[str, str]:
    return {c.source: c.title for c in get_index().chunks}


def cited_sources(sources: list[str], reply: str) -> list[str]:
    """Only the policy pages the answer actually links to (not everything retrieved)."""
    return [s for s in sources if s == FLIGHT_DATA_LABEL or s in reply]


def show_sources(sources: list[str]):
    if not sources:
        return
    titles = page_titles()
    with st.expander("Sources"):
        for src in sources:
            st.markdown(f"- [{titles[src]}]({src})" if src in titles else f"- {src}")


def new_chat():
    st.session_state.messages = []


def ask_example(question: str):
    st.session_state.pending_prompt = question


st.set_page_config(page_title="Maharaja Assistant (demo)", page_icon="✈️")

with st.sidebar:
    st.button("New chat", icon=":material/add:", on_click=new_chat, width="stretch")
    st.markdown(
        "**About this demo**\n\n"
        "- Policy answers come from Air India's public policy pages.\n"
        "- Flight results are **sample data**; nothing can be booked here.\n"
        "- Not affiliated with Air India. Always confirm on "
        "[airindia.com](https://www.airindia.com).")

st.title("✈️ Maharaja Assistant")
st.caption("Demo project, not affiliated with Air India. Answers may be inaccurate — "
           "always confirm on airindia.com.")

if not get_api_key():
    st.error("OPENAI_API_KEY is not set. See the README for setup.")
    st.stop()

# st.session_state survives Streamlit's reruns, so it holds the conversation.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Read the input first: a typed message or a clicked example both count as the prompt.
prompt = (st.chat_input("Ask about baggage, check-in, flights...", max_chars=MAX_INPUT_CHARS)
          or st.session_state.pop("pending_prompt", None))

if not st.session_state.messages and not prompt:
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        st.markdown(WELCOME)
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        cols[i % 2].button(example, on_click=ask_example, args=(example,), width="stretch")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=BOT_AVATAR if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        trace = Trace()
        sources: list[str] = []
        try:
            reply = st.write_stream(get_agent().stream_reply(st.session_state.messages, trace))
            sources = cited_sources(trace.sources, reply)
            show_sources(sources)
        except Exception as e:  # noqa: BLE001 — never show a traceback to users
            reply = None
            st.error(error_message(e))
            print(f"Agent error: {e!r}")  # visible in server logs, not to the user

    if reply:
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources})
    else:
        st.session_state.messages.pop()  # drop the unanswered question so history stays valid
