"""Maharaja-style airline assistant — a demo chatbot (not affiliated with Air India).

Run locally:  streamlit run app.py
"""

import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from flights import FlightProvider, MockAmadeusProvider, summarize_offers
from rag import PolicyIndex, format_results

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-6-luna")
MAX_HISTORY_MESSAGES = 20  # only the last N messages go to the model (bounds cost + latency)
MAX_OUTPUT_TOKENS = 1500  # public demo on my own key: cap the size of each answer
MAX_TOOL_ROUNDS = 3  # stop the model from calling tools in an endless loop
MAX_TOOL_CALLS = 8  # per user message: protects the API key and a real API's rate limits
MAX_INPUT_CHARS = 1000  # longer messages are cut off by the chat box
REQUEST_TIMEOUT_S = 30  # per OpenAI request

SYSTEM_PROMPT = """\
You are "Maharaja", the friendly virtual assistant of a demo app inspired by Air India.
You help travellers with Air India policies (baggage, check-in, cancellations, refunds,
pets, infants, medical assistance, travel documents) and with finding flights.

Style:
- Warm, polite and gracious, with a touch of Indian hospitality ("Namaste!" is welcome
  at the start of a conversation, not in every message).
- Concise: short paragraphs or bullet points. No walls of text.
- Reply in the language the user writes in: English, Hindi (Devanagari) or Hinglish
  (Hindi in Latin letters). The policy pages are in English: translate them faithfully
  and keep numbers, units, fees, flight numbers and airport codes exactly as written.

Policy questions:
- ALWAYS call `search_policies` before answering anything about Air India rules,
  allowances, fees or procedures. Never answer those from memory.
- Answer only from what the search returns. If the results don't cover the question,
  say you couldn't find it and point the user to airindia.com.
- Quote exact numbers (kg, fees, sizes) as written in the results, and end with a short
  "Source:" line linking the page you used.
- If an answer depends on details you don't have (cabin class, domestic vs international,
  fare brand), give the relevant options or ask a short follow-up question.

Flight search:
- Today is {today} (India time). Resolve relative dates ("tomorrow", "next Friday") from it.
- Use `search_flights` with 3-letter IATA codes (Delhi = DEL, Mumbai = BOM...). For a
  city with several airports use the city code (London = LON, New York = NYC, Goa = GOI)
  instead of asking which airport.
  If the origin, destination or date is missing, ask for it instead of guessing.
- Flights can be searched from today up to 360 days ahead; for dates outside that window,
  say so without searching.
- Each search covers one date. For a date range, search at most 7 dates; if the range
  is longer, ask the user to narrow it down (or pick a few evenly spaced dates and say so).
- Never invent flights, times or prices: only show what the tool returns.
- List options compactly, one line each: flight number, departure -> arrival time,
  duration, stops, price. Mention the checked baggage included and if few seats are left.
- Flight results are sample data for this demo, and you cannot book. To book, point the
  user to airindia.com.
- Earlier results stay in the conversation: answer follow-ups about them ("the 9:30 one")
  from there, and only search again if the route, date or class changes.

Scope:
- Only help with air travel and Air India topics. For anything else (hotels, coding,
  general trivia...), politely say it's outside what you can help with and steer back.
- This is a demo project and not an official Air India service. If the user asks
  whether you are official, say so clearly.
"""

TOOLS = [
    {
        "type": "function",
        "name": "search_policies",
        "description": "Search Air India's official policy and FAQ pages (baggage, check-in, "
        "refunds and cancellations, pets, infants and children, unaccompanied minors, "
        "medical assistance, travel documents). Returns the most relevant passages with "
        "their source URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short, standalone search query in English about ONE "
                    "topic, e.g. 'cabin baggage weight limit economy'. Resolve references "
                    "from the conversation. For questions with several parts, call the tool "
                    "once per part instead of one long query.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "search_flights",
        "description": "Search one-way Air India flights for a route and date. Returns "
        "options with flight numbers, local departure/arrival times, duration, stops, "
        "price and included checked baggage.",
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "IATA airport or city code, e.g. DEL, LON"},
                "destination": {"type": "string", "description": "IATA airport or city code, e.g. BOM, NYC"},
                "departure_date": {"type": "string", "description": "Departure date as YYYY-MM-DD"},
                "travel_class": {"type": "string", "enum": ["ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST"],
                                 "description": "Cabin class. Use ECONOMY unless the user says otherwise."},
                "adults": {"type": "integer", "description": "Number of adult passengers (1-9). Use 1 if not given."},
                "non_stop": {"type": "boolean", "description": "true to show only direct flights"},
            },
            "required": ["origin", "destination", "departure_date", "travel_class", "adults", "non_stop"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
FLIGHT_DATA_LABEL = "Sample flight data (mock provider, Amadeus Flight Offers API format)"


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


# ---------------------------------------------------------------------------
# Tools: what actually runs when the model asks for one
# ---------------------------------------------------------------------------
def run_tool(name: str, arguments: str, sources: list[str]) -> str:
    args = json.loads(arguments)
    if name == "search_policies":
        results = get_index().search(args["query"])
        print(f"[search_policies] {args['query']!r} -> "
              f"{[(c.source.rsplit('/', 1)[-1], round(s, 2)) for c, s in results]}")
        sources.extend(c.source for c, _ in results if c.source not in sources)
        return format_results(results)
    if name == "search_flights":
        response = get_flight_provider().search(
            origin=args["origin"].upper(), destination=args["destination"].upper(),
            departure_date=args["departure_date"], adults=args["adults"],
            travel_class=args["travel_class"], non_stop=args["non_stop"])
        print(f"[search_flights] {args} -> {response.get('meta', {}).get('count', response.get('errors'))}")
        if response.get("data") and FLIGHT_DATA_LABEL not in sources:
            sources.append(FLIGHT_DATA_LABEL)  # only label results that were actually shown
        return summarize_offers(response)
    return json.dumps({"error": f"Unknown tool: {name}"})


def safe_run_tool(name: str, arguments: str, sources: list[str]) -> str:
    """A failing tool shouldn't crash the chat: the model gets the error and can explain."""
    try:
        return run_tool(name, arguments, sources)
    except Exception as e:  # noqa: BLE001 — any tool bug becomes a message to the model
        print(f"[{name}] tool error: {e!r}")
        return json.dumps({"error": "This search failed unexpectedly. Apologise and suggest "
                                    "trying again or checking airindia.com."})


def system_prompt() -> str:
    today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A %d %B %Y")
    return SYSTEM_PROMPT.format(today=today)


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------
def stream_reply(history: list[dict], sources: list[str]):
    """Run the model, execute any tools it calls, and stream the final answer.

    Each round: the model either answers (text, which we stream) or asks for tools.
    If it asks for tools, we run them, append the results to the input and go again.
    """
    # Only role + content go to the API (we also store "sources" for the UI).
    input_items = [{"role": m["role"], "content": m["content"]}
                   for m in history[-MAX_HISTORY_MESSAGES:]]
    calls_made = 0

    for _ in range(MAX_TOOL_ROUNDS + 1):
        stream = get_client().responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt(),
            input=input_items,
            tools=TOOLS,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            store=False,  # don't keep user conversations on OpenAI's side...
            include=["reasoning.encrypted_content"],  # ...so reasoning must be passed back by us
            stream=True,
        )
        response = None
        for event in stream:
            if event.type == "response.output_text.delta":
                yield event.delta
            elif event.type == "response.completed":
                response = event.response

        if response is None:
            raise RuntimeError("Stream ended without a completed response")
        tool_calls = [item for item in response.output if item.type == "function_call"]
        if not tool_calls:
            return  # the model answered in text: we're done

        # Give the model back its own output (incl. the tool calls) plus each tool's result.
        # Every call needs an output, so calls over the budget get an error message instead.
        input_items += response.output
        for call in tool_calls:
            calls_made += 1
            if calls_made <= MAX_TOOL_CALLS:
                output = safe_run_tool(call.name, call.arguments, sources)
            else:
                output = json.dumps({"error": f"Search limit reached ({MAX_TOOL_CALLS} per message). "
                                              "Answer with the results you have and ask the user to "
                                              "narrow down the request."})
            input_items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})

    yield "\n\nSorry, I couldn't finish looking that up. Could you rephrase your question?"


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
        sources: list[str] = []
        try:
            reply = st.write_stream(stream_reply(st.session_state.messages, sources))
            sources = cited_sources(sources, reply)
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
